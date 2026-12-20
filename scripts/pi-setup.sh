#!/usr/bin/env bash
# Set up (or bring up to date) the research agent on a Raspberry Pi or any 64-bit Linux box.
# Safe to run again: each step checks first and only does what is missing.
#
#   On the Pi:      bash scripts/pi-setup.sh            (from a clone)
#   From the Mac:   ssh pi@raspberrypi.local 'bash -s' < scripts/pi-setup.sh
#
# Options (environment variables):
#   RA_DIR=~/research-agent     where the code and data/ live
#   RA_REPO=<git url>           default https://github.com/vgopal97/research-agent.git
#   RA_EXTRAS="openai"          uv extras to install (add "google" for Gemini)
#   RA_SKIP_SERVICE=1           install code and check the machine, but start no jobs
#   RA_NO_PULL=1                don't git pull (code was copied from the Mac by move-to-pi.sh)
#
# Run it again to update: it pulls the latest code, syncs packages and reinstalls the jobs.
set -euo pipefail

RA_DIR="${RA_DIR:-$HOME/research-agent}"
RA_REPO="${RA_REPO:-https://github.com/vgopal97/research-agent.git}"
RA_EXTRAS="${RA_EXTRAS:-openai}"

say()  { printf '\n== %s\n' "$*"; }
warn() { printf 'WARNING: %s\n' "$*" >&2; }
die()  { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

say "Checking the machine"
[ "$(uname -s)" = Linux ] || die "this script is for Linux (on a Mac use: uv run ra service install)"
arch="$(uname -m)"
case "$arch" in
  aarch64|arm64|x86_64) ;;
  armv7l|armv6l) die "32-bit OS ($arch). DuckDB has no 32-bit ARM build: reinstall with Raspberry Pi OS (64-bit)." ;;
  *) warn "untested CPU type $arch" ;;
esac
[ "$(getconf LONG_BIT)" = 64 ] || die "32-bit userland: install Raspberry Pi OS (64-bit) or Ubuntu arm64."
mem_mb=$(awk '/MemTotal/ {print int($2/1024)}' /proc/meminfo)
echo "cpu $arch, memory ${mem_mb} MB"
[ "$mem_mb" -ge 3500 ] || warn "under 4 GB of memory: large data loads may be slow or need swap"
root_dev=$(findmnt -n -o SOURCE / || true)
case "$root_dev" in
  /dev/mmcblk*) warn "running from the SD card ($root_dev). It works, but the databases are written daily: an SSD lasts longer. Set RA_BACKUP_DIR to a USB drive so backups survive a card failure." ;;
esac
free_gb=$(df -Pk "$HOME" | awk 'NR==2 {print int($4/1024/1024)}')
echo "free disk: ${free_gb} GB"
[ "$free_gb" -ge 5 ] || warn "under 5 GB free: a year of NSE + US data and 7 backups need several GB"
if command -v timedatectl >/dev/null; then
  if [ "$(timedatectl show -p NTPSynchronized --value 2>/dev/null)" != yes ]; then
    warn "clock not synced by NTP (the scheduler runs on IST and New York times): sudo timedatectl set-ntp true"
  fi
fi

say "System packages"
need=()
for p in git rsync sqlite3 curl; do command -v "$p" >/dev/null || need+=("$p"); done
[ -e /usr/share/zoneinfo/Asia/Kolkata ] || need+=(tzdata)
if [ ${#need[@]} -gt 0 ]; then
  if command -v apt-get >/dev/null && sudo -n true 2>/dev/null; then
    sudo apt-get update -qq && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "${need[@]}"
  else
    die "missing: ${need[*]}. Install them with: sudo apt-get install -y ${need[*]}"
  fi
fi
echo "ok"

say "uv (Python and packages)"
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
uv --version

say "Code in $RA_DIR"
export GIT_TERMINAL_PROMPT=0
if [ -d "$RA_DIR/.git" ] && [ "${RA_NO_PULL:-}" = 1 ]; then
  echo "using the copied code at $(git -C "$RA_DIR" log -1 --format='%h %s' 2>/dev/null || echo '?')"
elif [ -d "$RA_DIR/.git" ]; then
  git -C "$RA_DIR" pull --ff-only || warn "git pull failed (no GitHub access on this Pi, or local changes); keeping the current code. From the Mac, scripts/move-to-pi.sh --code-only updates it."
elif [ -e "$RA_DIR/src/research_agent" ]; then
  echo "found a copy without git; using it as is"
else
  git clone "$RA_REPO" "$RA_DIR" || die "clone failed. The repo is private: run 'gh auth login' or add a GitHub deploy key on this Pi, then run this again."
fi
cd "$RA_DIR"
extras=()
for e in $RA_EXTRAS; do extras+=(--extra "$e"); done
uv sync --frozen "${extras[@]}"

say "Settings (.env) and data"
mkdir -p data/logs
if [ ! -f .env ]; then
  cp .env.example .env
  echo "created .env from .env.example: fill in the keys (or copy it from the Mac with scripts/move-to-pi.sh)"
fi
chmod 600 .env
if [ ! -f data/market.duckdb ]; then
  uv run --no-sync ra init
  echo "new empty database. Copy the Mac's data/ (scripts/move-to-pi.sh) or run the first loads (README, Quick start)."
fi

if [ "${RA_SKIP_SERVICE:-}" = 1 ]; then
  say "Skipping the background jobs (RA_SKIP_SERVICE=1)"
  exit 0
fi

if ! grep -Eq '^RA_ADMIN_PASSWORD=.{12,}' .env && [ -z "${RA_ADMIN_PASSWORD:-}" ]; then
  warn "RA_ADMIN_PASSWORD (12+ characters) is not in .env: the dashboard won't start until it is"
fi

say "Background jobs (systemd user units)"
loginctl enable-linger "$USER" 2>/dev/null || sudo -n loginctl enable-linger "$USER" 2>/dev/null \
  || warn "could not keep jobs running after a reboot: run 'sudo loginctl enable-linger $USER' once"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
uv run --no-sync ra service install
uv run --no-sync ra service status

say "Done"
echo "logs: tail -f $RA_DIR/data/logs/tick.log $RA_DIR/data/logs/web.log"
