"""Daily housekeeping for a machine that runs unattended (a Raspberry Pi, or the Mac).

`ra maintain` runs every hour from the service jobs and:
  1. once a day, from $RA_BACKUP_HOUR (default 3, local time), backs up both databases into
     data/backups/YYYY-MM-DD/ (or $RA_BACKUP_DIR), taken while
     no tick is running, so neither is copied halfway through a write; each copy is checked by
     opening it; the newest $RA_BACKUP_KEEP (default 7) are kept
  2. rotates logs in data/logs/ past 5 MB (copy, then truncate, so running jobs keep writing)
  3. deletes telemetry traces older than $RA_TRACE_KEEP_DAYS (default 180)
  4. emails the admin, once a day at most, if the disk is nearly full or no tick has run for
     over an hour (a stopped timer is otherwise silent). A long job that stops the scheduler on
     purpose writes its reason to data/scheduler.paused and deletes it after; while that file is
     under 24 hours old, a stopped scheduler is not reported
"""

from __future__ import annotations

import os
import shutil
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

LOG_MAX_BYTES = 5 * 1024 * 1024
LOG_KEEP = 3
LOW_DISK_BYTES = 2 * 1024 ** 3
TICK_STALE = timedelta(hours=1)


@dataclass
class Report:
    lines: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)   # go to the admin by email

    def add(self, s: str) -> None:
        self.lines.append(s)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def backup_dir(project: Path) -> Path:
    d = os.environ.get("RA_BACKUP_DIR")
    return Path(d).expanduser() if d else project / "data" / "backups"


# ---- 1. backups ------------------------------------------------------------------------
def backup_sqlite(src: Path, dst: Path) -> None:
    """Online backup through SQLite's own API: consistent even if the dashboard has it open."""
    s = sqlite3.connect(f"file:{src}?mode=ro", uri=True)
    d = sqlite3.connect(dst)
    try:
        s.backup(d)
    finally:
        s.close()
        d.close()
    con = sqlite3.connect(dst)
    try:
        ok = con.execute("PRAGMA integrity_check").fetchone()[0]
    finally:
        con.close()
    if ok != "ok":
        raise RuntimeError(f"backup of {src.name} failed its integrity check: {ok}")


def backup_duckdb(src: Path, dst: Path) -> None:
    """Copy the file (and its WAL) while no tick is writing, then open the copy to check it."""
    import duckdb

    shutil.copy2(src, dst)
    wal = src.with_name(src.name + ".wal")
    if wal.exists():
        shutil.copy2(wal, dst.with_name(dst.name + ".wal"))
    con = duckdb.connect(str(dst), read_only=True)
    try:
        con.execute("SELECT count(*) FROM information_schema.tables").fetchone()
    finally:
        con.close()


def backup(market_db: Path, state_db: str, dest_root: Path, today: date, rep: Report, keep: int = 7) -> Path | None:
    dest = dest_root / today.isoformat()
    tmp = dest_root / f".{today.isoformat()}.partial"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    done = []
    state_path = Path(state_db.removeprefix("sqlite:///")) if "://" not in state_db or state_db.startswith(
        "sqlite:///") else None
    if state_path is not None and state_path.exists():
        backup_sqlite(state_path, tmp / state_path.name)
        done.append(state_path.name)
    elif state_path is None:
        rep.add(f"state DB is not SQLite ({state_db.split('://')[0]}): back it up with its own tools")
    if Path(market_db).exists():
        backup_duckdb(Path(market_db), tmp / Path(market_db).name)
        done.append(Path(market_db).name)
    if not done:
        shutil.rmtree(tmp, ignore_errors=True)
        rep.add("backup: nothing to back up yet")
        return None
    shutil.rmtree(dest, ignore_errors=True)
    tmp.rename(dest)
    size = sum(f.stat().st_size for f in dest.iterdir())
    rep.add(f"backup: {', '.join(done)} -> {dest} ({size / 1e6:.0f} MB)")
    prune_backups(dest_root, keep, rep)
    return dest


def prune_backups(root: Path, keep: int, rep: Report) -> None:
    days = sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
    for old in days[:-keep] if keep > 0 else []:
        shutil.rmtree(old, ignore_errors=True)
        rep.add(f"backup: removed {old.name}")


# ---- 2. logs ---------------------------------------------------------------------------
def rotate_logs(log_dir: Path, rep: Report, max_bytes: int = LOG_MAX_BYTES, keep: int = LOG_KEEP) -> None:
    if not log_dir.is_dir():
        return
    for log in sorted(log_dir.glob("*.log")):
        if log.stat().st_size <= max_bytes:
            continue
        for i in range(keep - 1, 0, -1):
            older = log.with_name(f"{log.name}.{i}")
            if older.exists():
                older.replace(log.with_name(f"{log.name}.{i + 1}"))
        shutil.copy2(log, log.with_name(f"{log.name}.1"))
        with open(log, "r+b") as f:   # the jobs hold it open in append mode: truncating is safe
            f.truncate(0)
        rep.add(f"log rotated: {log.name}")


# ---- 3. traces -------------------------------------------------------------------------
def prune_traces(trace_dir: Path, today: date, keep_days: int, rep: Report) -> None:
    if not trace_dir.is_dir() or keep_days <= 0:
        return
    cutoff = today - timedelta(days=keep_days)
    n = 0
    for f in trace_dir.glob("*.jsonl"):
        try:
            d = date.fromisoformat(f.stem)
        except ValueError:
            continue
        if d < cutoff:
            f.unlink()
            n += 1
    if n:
        rep.add(f"traces: removed {n} day(s) older than {keep_days} days")


# ---- 4. health -------------------------------------------------------------------------
def check_disk(path: Path, rep: Report, low: int = LOW_DISK_BYTES) -> None:
    free = shutil.disk_usage(path).free
    rep.add(f"disk: {free / 1024 ** 3:.1f} GB free")
    if free < low:
        rep.problems.append(f"Disk space is low: {free / 1024 ** 3:.1f} GB free where the research agent keeps "
                            f"its data ({path}). Data loads and backups stop when it is full. Lower "
                            f"RA_BACKUP_KEEP, move RA_BACKUP_DIR to a USB drive, or free some space.")


PAUSE_FILE = "scheduler.paused"   # in data/: the scheduler is stopped on purpose (e.g. a long backfill)
PAUSE_MAX = timedelta(hours=24)


def planned_pause(project: Path, now_utc: datetime) -> str | None:
    """The reason in data/scheduler.paused, if the scheduler was stopped on purpose within 24h."""
    f = project / "data" / PAUSE_FILE
    if not f.exists():
        return None
    since = datetime.fromtimestamp(f.stat().st_mtime, timezone.utc)
    if now_utc - since > PAUSE_MAX:
        return None   # a pause that long is forgotten, not planned: alert again
    return f.read_text().strip() or "no reason given"


def check_tick(store, now_utc: datetime, rep: Report, project: Path | None = None) -> None:
    last = store.last_log("tick")
    if last is None:
        rep.add("tick: has never run")
        return
    if last.tzinfo is None:
        last = last.replace(tzinfo=timezone.utc)
    age = now_utc - last
    rep.add(f"tick: last ran {age.total_seconds() / 60:.0f} min ago")
    pause = planned_pause(project, now_utc) if project is not None else None
    if age > TICK_STALE and pause:
        rep.add(f"tick: paused on purpose ({pause}); no alert")
    elif age > TICK_STALE:
        rep.problems.append(f"The scheduler has not run since {last:%Y-%m-%d %H:%M} UTC, so no data loads, drops "
                            f"or email replies are happening. On the machine, run `ra service status` and look at "
                            f"data/logs/tick.log; `ra service install` restarts it.")


# ---- the job ---------------------------------------------------------------------------
def wait_for_lock(lock_path: Path, wait_s: int, poll_s: int = 60):
    """Take the tick lock, waiting for a running tick (a drop can take a while) up to wait_s."""
    from research_agent.scheduler import TickLock, TickLocked

    deadline = time.monotonic() + wait_s
    while True:
        lock = TickLock(lock_path)
        try:
            return lock.__enter__()
        except TickLocked:
            if time.monotonic() >= deadline:
                raise
            time.sleep(poll_s)


def maintain(project: Path, market_db: Path, state_db: str, store, *, now_utc: datetime | None = None,
             mcfg=None, tr=None, lock_wait_s: int = 50 * 60, force_backup: bool = False) -> Report:
    now = now_utc or datetime.now(timezone.utc)
    local = now.astimezone()
    today = local.date()
    rep = Report()
    due = not (backup_dir(project) / today.isoformat()).exists() and local.hour >= _env_int("RA_BACKUP_HOUR", 3)
    if due or force_backup:
        from research_agent.scheduler import TickLocked

        try:
            lock = wait_for_lock(project / "data" / "tick.lock", lock_wait_s)
        except TickLocked:
            rep.add("backup: a scheduler run is still going; trying again next hour")
        else:
            try:
                backup(market_db, state_db, backup_dir(project), today, rep,
                       keep=_env_int("RA_BACKUP_KEEP", 7))
            except Exception as e:  # noqa: BLE001 - report, carry on with the rest
                rep.problems.append(f"The daily backup failed: {e}")
            finally:
                lock.__exit__(None, None, None)
    rotate_logs(project / "data" / "logs", rep)
    prune_traces(Path(os.environ.get("RA_TRACE_DIR", project / "data" / "traces")), today,
                 _env_int("RA_TRACE_KEEP_DAYS", 180), rep)
    if store is not None:
        from research_agent.webaccess import store as web_store

        try:
            web_store.prune(store.eng)
        except Exception as e:  # noqa: BLE001
            rep.add(f"web cache: prune failed: {e}")
        from research_agent.news import store as news_store

        try:
            news_store.prune(store.eng)
        except Exception as e:  # noqa: BLE001
            rep.add(f"news log: prune failed: {e}")
        from research_agent.health import apis

        try:
            n = apis.prune_calls(store.eng, _env_int("RA_API_CALLS_KEEP_DAYS", apis.CALLS_KEEP_DAYS))
            if n:
                rep.add(f"telemetry: removed {n} API call records older than the retention window")
        except Exception as e:  # noqa: BLE001
            rep.add(f"telemetry: prune failed: {e}")
    check_disk(backup_dir(project) if backup_dir(project).exists() else project, rep)
    if store is not None:
        check_tick(store, now, rep, project)
    if rep.problems and store is not None:
        key = f"{today.isoformat()}:"
        if store.last_log("health_alert", key) is None:
            store.log(None, "maintain", "health_alert", key + " " + " | ".join(rep.problems))
            if mcfg is not None and tr is not None:
                from research_agent.mail import messages as M

                tr.send(M.build(mcfg, to=mcfg.admin, subject=M.admin_subject("Research agent needs a look"),
                                text="\n\n".join(rep.problems)))
                rep.add("health: emailed the admin")
    return rep
