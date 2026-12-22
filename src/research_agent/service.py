"""Background jobs, the same on a Mac and on Linux (e.g. a Raspberry Pi).

Three jobs, all started from the project folder so they read its `.env` and data/:
  tick      `ra tick` every N minutes (scheduler; does what is due and exits)
  maintain  `ra maintain` hourly (daily backup, log rotation, disk and scheduler health)
  web       `ra web`, always on, restarted if it stops (the admin dashboard on the LAN)
macOS gets LaunchAgents (launchd), Linux gets systemd user units, and anything else gets the
commands to put in cron. Every job runs `python -m research_agent.cli` with PYTHONPATH=src,
which works whatever the venv is called (.venv, or .venv.nosync on an iCloud-synced Mac).
No secrets go in the job files.
"""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import escape

PREFIX = "research-agent"


@dataclass
class Job:
    name: str              # tick | web
    args: list[str]        # after `python -m research_agent.cli`
    every_min: int | None  # periodic; None = always on

    @property
    def label(self) -> str:
        return f"com.{PREFIX}.{self.name}"

    @property
    def unit(self) -> str:
        return f"{PREFIX}-{self.name}"


ALL_JOBS = ("tick", "maintain", "web")


def jobs(every_min: int = 15, web: bool = True) -> list[Job]:
    out = [Job("tick", ["tick"], every_min), Job("maintain", ["maintain"], 60)]
    if web:
        out.append(Job("web", ["web"], None))
    return out


def _cmd(job: Job, python: str) -> list[str]:
    return [python, "-m", "research_agent.cli", *job.args]


# ---- macOS -----------------------------------------------------------------------------
def launchd_plist(job: Job, project: Path, python: str | None = None) -> str:
    py = python or sys.executable
    log = project / "data" / "logs" / f"{job.name}.log"
    args = "".join(f"<string>{escape(a)}</string>" for a in _cmd(job, py))
    timing = (f"<key>StartInterval</key><integer>{job.every_min * 60}</integer>" if job.every_min
              else "<key>KeepAlive</key><true/><key>ThrottleInterval</key><integer>30</integer>")
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>{job.label}</string>
  <key>ProgramArguments</key><array>{args}</array>
  <key>WorkingDirectory</key><string>{escape(str(project))}</string>
  <key>EnvironmentVariables</key><dict>
    <key>PYTHONPATH</key><string>{escape(str(project / "src"))}</string>
    <key>PATH</key><string>/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin</string>
  </dict>
  {timing}
  <key>RunAtLoad</key><true/>
  <key>StandardOutPath</key><string>{escape(str(log))}</string>
  <key>StandardErrorPath</key><string>{escape(str(log))}</string>
</dict>
</plist>
"""


# ---- Linux -----------------------------------------------------------------------------
def systemd_units(job: Job, project: Path, python: str | None = None) -> dict[str, str]:
    py = python or sys.executable
    log = project / "data" / "logs" / f"{job.name}.log"
    always = job.every_min is None
    service = f"""[Unit]
Description=Research agent {job.name}
After=network-online.target
Wants=network-online.target

[Service]
Type={"simple" if always else "oneshot"}
WorkingDirectory={project}
Environment=PYTHONPATH={project / "src"}
Environment=PYTHONUNBUFFERED=1
ExecStart={" ".join(_cmd(job, py))}
StandardOutput=append:{log}
StandardError=append:{log}
""" + ("Restart=always\nRestartSec=30\n\n[Install]\nWantedBy=default.target\n" if always
       else "TimeoutStartSec=3h\n")
    units = {f"{job.unit}.service": service}
    if not always:
        units[f"{job.unit}.timer"] = f"""[Unit]
Description=Run research agent {job.name} every {job.every_min} minutes

[Timer]
# OnActiveSec: also fire a minute after the timer (re)starts. Without it, a timer restarted by
# `ra service install` after boot has no next run: OnBootSec has passed and OnUnitActiveSec
# counts from a service run that never comes.
OnActiveSec=1min
OnBootSec=2min
OnUnitActiveSec={job.every_min}min
Persistent=true

[Install]
WantedBy=timers.target
"""
    return units


def systemd_dir() -> Path:
    return Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "systemd" / "user"


def cron_lines(js: list[Job], project: Path, python: str | None = None) -> list[str]:
    py = python or sys.executable
    out = []
    for j in js:
        cmd = f"cd {project} && PYTHONPATH=src {' '.join(_cmd(j, py))} >> data/logs/{j.name}.log 2>&1"
        if j.every_min is None:
            out.append(f"@reboot {cmd}")
        elif j.every_min % 60 == 0:
            out.append(f"7 */{j.every_min // 60} * * * {cmd}" if j.every_min > 60 else f"7 * * * * {cmd}")
        else:
            out.append(f"*/{j.every_min} * * * * {cmd}")
    return out


def platform() -> str:
    if sys.platform == "darwin":
        return "launchd"
    if sys.platform.startswith("linux") and shutil.which("systemctl"):
        return "systemd"
    return "cron"


def _run(*args) -> subprocess.CompletedProcess:
    return subprocess.run(list(args), capture_output=True, text=True)


def show(js: list[Job], project: Path) -> str:
    kind = platform()
    parts = []
    for j in js:
        if kind == "launchd":
            parts.append(f"# ~/Library/LaunchAgents/{j.label}.plist\n{launchd_plist(j, project)}")
        elif kind == "systemd":
            parts += [f"# {systemd_dir() / n}\n{t}" for n, t in systemd_units(j, project).items()]
    if kind == "cron":
        parts.append("# crontab -e\n" + "\n".join(cron_lines(js, project)))
    return "\n".join(parts)


def install(js: list[Job], project: Path) -> list[str]:
    """Install (or reinstall) the jobs. Returns lines to print; raises RuntimeError on failure."""
    (project / "data" / "logs").mkdir(parents=True, exist_ok=True)
    kind = platform()
    if kind == "cron":
        raise RuntimeError("no launchd or systemd here; add these with `crontab -e`:\n"
                           + "\n".join(cron_lines(js, project)))
    uninstall(js, quiet=True)
    if kind == "launchd":
        domain = f"gui/{os.getuid()}"
        d = Path.home() / "Library" / "LaunchAgents"
        d.mkdir(parents=True, exist_ok=True)
        for j in js:
            path = d / f"{j.label}.plist"
            path.write_text(launchd_plist(j, project))
            r = _run("launchctl", "bootstrap", domain, str(path))
            if r.returncode:
                raise RuntimeError(f"launchctl failed for {j.name}: {r.stderr.strip()}")
        return [f"installed with launchd: {', '.join(j.name for j in js)}; logs in data/logs/"]
    d = systemd_dir()
    d.mkdir(parents=True, exist_ok=True)
    for j in js:
        for name, text in systemd_units(j, project).items():
            (d / name).write_text(text)
    _run("systemctl", "--user", "daemon-reload")
    for j in js:
        target = f"{j.unit}.timer" if j.every_min else f"{j.unit}.service"
        r = _run("systemctl", "--user", "enable", "--now", target)
        if r.returncode:
            raise RuntimeError(f"systemctl failed for {j.name}: {r.stderr.strip()}")
    out = [f"installed with systemd (user units): {', '.join(j.name for j in js)}; logs in data/logs/"]
    user = os.environ.get("USER") or ""
    if "Linger=yes" not in _run("loginctl", "show-user", user, "-p", "Linger").stdout:
        out.append(f"so they run after a reboot without logging in, run once: sudo loginctl enable-linger {user}")
    return out


def uninstall(js: list[Job], quiet: bool = False) -> list[str]:
    kind = platform()
    if kind == "launchd":
        domain = f"gui/{os.getuid()}"
        for j in js:
            _run("launchctl", "bootout", f"{domain}/{j.label}")
            if not quiet:
                (Path.home() / "Library" / "LaunchAgents" / f"{j.label}.plist").unlink(missing_ok=True)
    elif kind == "systemd":
        for j in js:
            _run("systemctl", "--user", "disable", "--now", f"{j.unit}.timer", f"{j.unit}.service")
            if not quiet:
                for n in systemd_units(j, Path(".")):
                    (systemd_dir() / n).unlink(missing_ok=True)
        _run("systemctl", "--user", "daemon-reload")
    return [] if quiet else ["removed: " + ", ".join(j.name for j in js)]


def status(js: list[Job]) -> list[str]:
    kind = platform()
    out = []
    for j in js:
        if kind == "launchd":
            r = _run("launchctl", "print", f"gui/{os.getuid()}/{j.label}")
            out.append(f"{j.name}: {'loaded' if r.returncode == 0 else 'not installed'}")
        elif kind == "systemd":
            target = f"{j.unit}.timer" if j.every_min else f"{j.unit}.service"
            r = _run("systemctl", "--user", "is-active", target)
            out.append(f"{j.name}: {r.stdout.strip() or 'not installed'}")
        else:
            out.append(f"{j.name}: check `crontab -l`")
    return out


# ---- clock ------------------------------------------------------------------------------
def clock_synced() -> bool:
    """False only when systemd says the clock is not NTP-synced yet. A Raspberry Pi has no
    battery-backed clock: right after boot it guesses the time until it reaches the internet,
    and a tick then would judge load windows and drop slots by the wrong time. Machines without
    timedatectl (a Mac, containers) count as synced."""
    if not sys.platform.startswith("linux") or not shutil.which("timedatectl"):
        return True
    try:
        r = subprocess.run(["timedatectl", "show", "-p", "NTPSynchronized", "--value"],
                           capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return True
    return r.returncode != 0 or r.stdout.strip() != "no"


# ---- dashboard address -----------------------------------------------------------------
def lan_ip() -> str | None:
    """This machine's address on the local network (the WiFi/Ethernet IP). Sends no packets."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("192.0.2.1", 80))   # TEST-NET address: only picks the outgoing interface
        ip = s.getsockname()[0]
        return None if ip.startswith("127.") else ip
    except OSError:
        return None
    finally:
        s.close()


def web_urls(host: str, port: int) -> list[str]:
    if host in ("0.0.0.0", "::", ""):
        urls = []
        ip = lan_ip()
        if ip:
            urls.append(f"http://{ip}:{port}")
        name = socket.gethostname().split(".")[0]
        urls.append(f"http://{name}.local:{port}")
        urls.append(f"http://localhost:{port}")
        return urls
    return [f"http://{host}:{port}"]
