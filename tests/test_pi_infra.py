"""Running unattended on a Raspberry Pi: daily backups, log rotation, health alerts, and a mailbox
shared with another program."""

from __future__ import annotations

import sqlite3
from datetime import date, datetime, timedelta, timezone

import duckdb
import pytest

from research_agent import maintain as MN
from research_agent.mail.config import MailConfig
from research_agent.mail.transport import MemoryTransport, SmtpImapTransport, headers_to_us
from research_agent.scheduler import TickLock
from research_agent.state.store import Store, make_engine

CFG = MailConfig(address="agent.research@gmail.com", password="x", admin="boss@example.com")
NOW = datetime(2026, 12, 20, 3, 30, tzinfo=timezone.utc)


@pytest.fixture
def proj(tmp_path, monkeypatch):
    for k in ("RA_BACKUP_DIR", "RA_BACKUP_KEEP", "RA_BACKUP_HOUR", "RA_TRACE_DIR", "RA_TRACE_KEEP_DAYS"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("RA_BACKUP_HOUR", "0")
    (tmp_path / "data" / "logs").mkdir(parents=True)
    con = duckdb.connect(str(tmp_path / "data" / "market.duckdb"))
    con.execute("CREATE TABLE prices (d DATE, close DOUBLE)")
    con.execute("INSERT INTO prices VALUES ('2026-12-18', 101.5)")
    con.close()
    return tmp_path


def _store(proj):
    return Store(make_engine(str(proj / "data" / "state.sqlite")))


def test_backup_copies_both_databases_and_checks_them(proj):
    store = _store(proj)
    store.log(None, "scheduler", "tick", "tick")
    rep = MN.maintain(proj, proj / "data" / "market.duckdb", str(proj / "data" / "state.sqlite"), store,
                      now_utc=NOW, lock_wait_s=0)
    day = NOW.astimezone().date().isoformat()
    dest = proj / "data" / "backups" / day
    assert (dest / "state.sqlite").exists() and (dest / "market.duckdb").exists()
    c = duckdb.connect(str(dest / "market.duckdb"), read_only=True)
    assert c.execute("SELECT close FROM prices").fetchone()[0] == 101.5
    c.close()
    s = sqlite3.connect(dest / "state.sqlite")
    assert s.execute("SELECT count(*) FROM audit_log").fetchone()[0] >= 1
    s.close()
    assert any(line.startswith("backup: ") for line in rep.lines)
    assert not list((proj / "data" / "backups").glob(".*partial"))

    # once a day: the next hourly run doesn't back up again
    rep2 = MN.maintain(proj, proj / "data" / "market.duckdb", str(proj / "data" / "state.sqlite"), store,
                       now_utc=NOW + timedelta(hours=1), lock_wait_s=0)
    assert not any(line.startswith("backup: ") for line in rep2.lines)


def test_backup_waits_for_backup_hour(proj, monkeypatch):
    monkeypatch.setenv("RA_BACKUP_HOUR", "25")   # never due
    rep = MN.maintain(proj, proj / "data" / "market.duckdb", str(proj / "data" / "state.sqlite"), None,
                      now_utc=NOW, lock_wait_s=0)
    assert not (proj / "data" / "backups").exists() and not rep.problems


def test_backup_skips_while_a_tick_runs(proj):
    with TickLock(proj / "data" / "tick.lock"):
        rep = MN.maintain(proj, proj / "data" / "market.duckdb", str(proj / "data" / "state.sqlite"), None,
                          now_utc=NOW, lock_wait_s=0)
    assert any("trying again next hour" in line for line in rep.lines)
    assert not (proj / "data" / "backups").exists()


def test_keeps_the_newest_backups(proj, monkeypatch):
    root = proj / "data" / "backups"
    for d in ("2026-12-01", "2026-12-02", "2026-12-03"):
        (root / d).mkdir(parents=True)
    monkeypatch.setenv("RA_BACKUP_KEEP", "2")
    MN.maintain(proj, proj / "data" / "market.duckdb", str(proj / "data" / "state.sqlite"), None,
                now_utc=NOW, lock_wait_s=0)
    assert sorted(p.name for p in root.iterdir()) == ["2026-12-03", NOW.astimezone().date().isoformat()]


def test_backup_dir_setting(proj, monkeypatch, tmp_path_factory):
    usb = tmp_path_factory.mktemp("usb")
    monkeypatch.setenv("RA_BACKUP_DIR", str(usb))
    MN.maintain(proj, proj / "data" / "market.duckdb", str(proj / "data" / "state.sqlite"), None,
                now_utc=NOW, lock_wait_s=0)
    assert (usb / NOW.astimezone().date().isoformat() / "market.duckdb").exists()


def test_rotate_logs_keeps_the_file_open_for_writers(proj):
    log = proj / "data" / "logs" / "web.log"
    w = open(log, "ab")   # what systemd's StandardOutput=append: holds
    w.write(b"x" * 200)
    w.flush()
    rep = MN.Report()
    MN.rotate_logs(log.parent, rep, max_bytes=100, keep=2)
    assert (log.parent / "web.log.1").stat().st_size == 200 and log.stat().st_size == 0
    w.write(b"after")
    w.flush()
    w.close()
    assert log.read_bytes() == b"after"   # append mode: no hole of zeros before it
    log.write_bytes(b"y" * 200)
    MN.rotate_logs(log.parent, rep, max_bytes=100, keep=2)
    assert (log.parent / "web.log.2").stat().st_size == 200 and (log.parent / "web.log.1").read_bytes() == b"y" * 200


def test_prune_traces(tmp_path):
    for d in ("2026-01-01", "2026-12-01", "notes"):
        (tmp_path / f"{d}.jsonl").write_text("{}")
    rep = MN.Report()
    MN.prune_traces(tmp_path, date(2026, 12, 20), 180, rep)
    assert sorted(p.stem for p in tmp_path.iterdir()) == ["2026-12-01", "notes"]


def test_stopped_scheduler_emails_the_admin_once_a_day(proj, monkeypatch):
    monkeypatch.setenv("RA_BACKUP_HOUR", "25")
    store = _store(proj)
    store.log(None, "scheduler", "tick", "tick")
    tr = MemoryTransport()
    later = datetime.now(timezone.utc) + timedelta(hours=3)
    args = (proj, proj / "data" / "market.duckdb", str(proj / "data" / "state.sqlite"), store)
    rep = MN.maintain(*args, now_utc=later, mcfg=CFG, tr=tr, lock_wait_s=0)
    assert rep.problems and "scheduler has not run" in rep.problems[0]
    assert len(tr.sent) == 1 and tr.sent[0]["To"] == "boss@example.com"
    MN.maintain(*args, now_utc=later + timedelta(hours=1), mcfg=CFG, tr=tr, lock_wait_s=0)
    assert len(tr.sent) == 1   # same day: not again

    fresh = MN.maintain(*args, now_utc=datetime.now(timezone.utc), mcfg=CFG, tr=MemoryTransport(), lock_wait_s=0)
    assert not fresh.problems


def test_low_disk_is_a_problem(tmp_path):
    rep = MN.Report()
    MN.check_disk(tmp_path, rep, low=10 ** 18)
    assert rep.problems and "Disk space is low" in rep.problems[0]


# ---- shared mailbox --------------------------------------------------------------------
def test_is_ours_only_plus_addresses():
    shared = MailConfig(address="agent.research@gmail.com", password="x", admin="b@x.com", shared=True)
    assert shared.is_ours(["Agent.Research+s1abc@gmail.com"])
    assert not shared.is_ours(["agent.research@gmail.com"])               # the other program's mail
    assert not shared.is_ours(["agent.research+x@other.com", "someone@gmail.com"])
    assert not shared.is_ours(["agent.researcher+x@gmail.com"])
    assert headers_to_us(shared, b"To: Agent <agent.research+p4@gmail.com>\r\nCc: z@y.com\r\n\r\n")
    assert headers_to_us(shared, b"To: agent.research@gmail.com\r\nDelivered-To: agent.research+f2@gmail.com\r\n\r\n")
    assert not headers_to_us(shared, b"To: agent.research@gmail.com\r\n\r\n")


def test_from_env_shared(monkeypatch):
    monkeypatch.setenv("RA_MAIL_ADDRESS", "a@gmail.com")
    monkeypatch.setenv("RA_MAIL_PASSWORD", "p")
    monkeypatch.setenv("RA_ADMIN_EMAIL", "b@x.com")
    monkeypatch.delenv("RA_MAIL_SHARED", raising=False)
    assert MailConfig.from_env().shared is False
    monkeypatch.setenv("RA_MAIL_SHARED", "1")
    assert MailConfig.from_env().shared is True


class FakeImap:
    """Enough of imaplib.IMAP4_SSL: two unread messages, one for the agent and one for someone else."""

    def __init__(self, msgs):
        self.msgs, self.seen = msgs, set()

    def __call__(self, *a, **k):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def login(self, *a):
        return "OK", []

    def select(self, *a):
        return "OK", []

    def search(self, _charset, crit):
        assert crit == "UNSEEN"
        return "OK", [b" ".join(n for n in self.msgs if n not in self.seen)]

    def fetch(self, num, what):
        raw = self.msgs[num]
        if "HEADER.FIELDS" in what:
            return "OK", [(b"hdr", raw.split(b"\r\n\r\n", 1)[0] + b"\r\n\r\n"), b")"]
        assert "PEEK" in what      # never marks seen as a side effect
        return "OK", [(b"body", raw), b")"]

    def store(self, num, op, flag):
        assert op == "+FLAGS" and flag == "\\Seen"
        self.seen.add(num)
        return "OK", []


def test_shared_inbox_leaves_other_mail_unread(monkeypatch):
    ours = b"To: agent.research+s9@gmail.com\r\nFrom: x@y.com\r\nSubject: q\r\n\r\nhello"
    theirs = b"To: agent.research@gmail.com\r\nFrom: z@y.com\r\nSubject: other\r\n\r\nnot for us"
    fake = FakeImap({b"1": ours, b"2": theirs})
    monkeypatch.setattr("research_agent.mail.transport.imaplib.IMAP4_SSL", fake)
    shared = MailConfig(address="agent.research@gmail.com", password="x", admin="b@x.com", shared=True)
    assert SmtpImapTransport(shared).fetch_new() == [ours]
    assert fake.seen == {b"1"}

    fake2 = FakeImap({b"1": ours, b"2": theirs})
    monkeypatch.setattr("research_agent.mail.transport.imaplib.IMAP4_SSL", fake2)
    assert len(SmtpImapTransport(CFG).fetch_new()) == 2 and fake2.seen == {b"1", b"2"}   # not shared: all


def test_admin_subjects_are_tagged():
    from research_agent.mail import messages as M

    assert M.admin_subject("Approve plan: X (drop 3)", reply_needed=True) == \
        "[ADMIN_ONLY] [REPLY NEEDED] Approve plan: X (drop 3)"
    assert M.admin_subject("Budget alert") == "[ADMIN_ONLY] Budget alert"


def test_planned_pause_is_not_an_alert(proj, monkeypatch):
    import os

    monkeypatch.setenv("RA_BACKUP_HOUR", "25")
    store = _store(proj)
    store.log(None, "scheduler", "tick", "tick")
    later = datetime.now(timezone.utc) + timedelta(hours=3)
    pause = proj / "data" / "scheduler.paused"
    pause.write_text("US backfill")
    args = (proj, proj / "data" / "market.duckdb", str(proj / "data" / "state.sqlite"), store)
    tr = MemoryTransport()
    rep = MN.maintain(*args, now_utc=later, mcfg=CFG, tr=tr, lock_wait_s=0)
    assert not rep.problems and not tr.sent and any("paused on purpose (US backfill)" in x for x in rep.lines)

    old = (later - timedelta(hours=30)).timestamp()
    os.utime(pause, (old, old))             # forgotten for over a day: alert after all
    rep = MN.maintain(*args, now_utc=later, mcfg=CFG, tr=tr, lock_wait_s=0)
    assert rep.problems and len(tr.sent) == 1


def test_tick_waits_for_the_clock(monkeypatch, capsys):
    from types import SimpleNamespace as NS

    from research_agent import cli
    from research_agent import service as SV

    monkeypatch.setattr(SV.sys, "platform", "linux")
    monkeypatch.setattr(SV.shutil, "which", lambda _: "/usr/bin/timedatectl")
    monkeypatch.setattr(SV.subprocess, "run", lambda *a, **k: NS(returncode=0, stdout="no\n"))
    assert SV.clock_synced() is False
    assert cli._tick(NS()) == 0 and "clock not synced" in capsys.readouterr().out   # touches nothing
    assert cli._maintain(NS()) == 0
    monkeypatch.setattr(SV.subprocess, "run", lambda *a, **k: NS(returncode=0, stdout="yes\n"))
    assert SV.clock_synced() is True
    monkeypatch.setattr(SV.shutil, "which", lambda _: None)
    assert SV.clock_synced() is True
