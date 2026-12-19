#!/usr/bin/env bash
# Move the research agent from this Mac to a Raspberry Pi, or update the Pi's code.
# Run from the project folder on the Mac, in your terminal (it reads keys from ~/.zshrc or .env).
#
#   scripts/move-to-pi.sh pi@raspberrypi.local              first move: code, data, settings, jobs
#   scripts/move-to-pi.sh pi@raspberrypi.local --code-only  later: new code only, jobs restarted
#
# The Pi needs no GitHub access: the code is copied from here. Needs `ssh pi@...` to work
# without a password (ssh-copy-id pi@raspberrypi.local sets that up).
# Options: --dir research-agent (folder in the Pi user's home), --force (replace data the Pi
# already has), --keep-mac-jobs (don't stop this Mac's jobs; then two schedulers run).
set -euo pipefail

die()  { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
say()  { printf '\n== %s\n' "$*"; }

[ $# -ge 1 ] || die "usage: scripts/move-to-pi.sh user@host [--code-only] [--dir research-agent] [--force]"
PI="$1"; shift
DIR=research-agent CODE_ONLY=0 FORCE=0 KEEP_MAC=0
while [ $# -gt 0 ]; do
  case "$1" in
    --code-only) CODE_ONLY=1 ;;
    --dir) DIR="$2"; shift ;;
    --force) FORCE=1 ;;
    --keep-mac-jobs) KEEP_MAC=1 ;;
    *) die "unknown option $1" ;;
  esac
  shift
done
[ -d src/research_agent ] || die "run this from the project folder (the one with src/research_agent)"
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=10 "$PI")

say "Connecting to $PI"
"${SSH[@]}" true 2>/dev/null || die "can't ssh to $PI without a password. Run: ssh-copy-id $PI"
"${SSH[@]}" 'uname -m; getconf LONG_BIT' | tr '\n' ' '; echo
[ "$("${SSH[@]}" getconf LONG_BIT)" = 64 ] || die "the Pi runs a 32-bit OS; DuckDB needs Raspberry Pi OS (64-bit)"

say "Copying code to $PI:$DIR"
rsync -az --exclude '.venv*' --exclude 'data/' --exclude '.env' --exclude '.env.bak*' \
  --exclude '__pycache__' --exclude '.pytest_cache' --exclude '.pre-git-backup' --exclude '.DS_Store' \
  ./ "$PI:$DIR/"

if [ "$CODE_ONLY" = 1 ]; then
  say "Updating packages and restarting the jobs on the Pi"
  "${SSH[@]}" "RA_DIR=\$HOME/$DIR RA_NO_PULL=1 bash \$HOME/$DIR/scripts/pi-setup.sh"
  exit 0
fi

if "${SSH[@]}" "test -f $DIR/data/state.sqlite" && [ "$FORCE" = 0 ]; then
  die "the Pi already has data in $DIR/data. To replace it with this Mac's, run again with --force (the Pi's jobs are stopped first)."
fi

say "Installing on the Pi (no jobs yet)"
"${SSH[@]}" "RA_DIR=\$HOME/$DIR RA_NO_PULL=1 RA_SKIP_SERVICE=1 bash \$HOME/$DIR/scripts/pi-setup.sh"

say "Settings"
keys=$(grep -oE '^#? ?[A-Z][A-Z0-9_]+=' .env.example | tr -d '# =' | sort -u)
envfile=$(mktemp); chmod 600 "$envfile"; trap 'rm -f "$envfile"' EXIT
if [ -f .env ]; then
  cp .env "$envfile"
  echo "using this folder's .env"
else
  # keys live in ~/.zshrc on this Mac: read them from an interactive zsh, not just this shell
  shellenv=$(zsh -i -c 'env' 2>/dev/null || env)
  {
    echo "# Copied from the Mac by scripts/move-to-pi.sh on $(date '+%Y-%m-%d %H:%M')"
    for k in $keys; do
      v=$(printf '%s\n' "$shellenv" | sed -n "s/^$k=//p" | head -1)
      [ -n "$v" ] && printf '%s=%s\n' "$k" "$v"
    done
  } > "$envfile"
  echo "built from your shell settings: $(grep -c '=' "$envfile" | tr -d ' ') keys"
fi
# models: if none are set, keep the defaults .env.example names (else the code falls back to Anthropic)
for k in RA_LEAD_MODEL RA_WORKER_MODEL; do
  grep -q "^$k=" "$envfile" || grep "^$k=" .env.example >> "$envfile" || true
done
grep -q '^RA_MAIL_SHARED=' "$envfile" || printf '# the mailbox is shared with another program on the Pi: read only our +tag mail\nRA_MAIL_SHARED=1\n' >> "$envfile"
grep -Eq '^RA_ADMIN_PASSWORD=.{12,}' "$envfile" || echo "note: no RA_ADMIN_PASSWORD (12+ chars) yet; the dashboard waits for it (add it to $DIR/.env on the Pi)"
grep -oE '^[A-Z0-9_]+' "$envfile" | sed 's/^/  /'
"${SSH[@]}" "cd $DIR && { [ -f .env ] && cp .env .env.bak.\$(date +%s) || true; } && umask 077 && cat > .env && chmod 600 .env" < "$envfile"

if [ "$KEEP_MAC" = 0 ]; then
  say "Stopping this Mac's jobs (two schedulers would send every email twice)"
  PYTHONPATH=src uv run --no-sync python -m research_agent.cli service uninstall 2>/dev/null || true
  for j in tick maintain web; do   # in case the venv above couldn't start
    launchctl bootout "gui/$(id -u)/com.research-agent.$j" 2>/dev/null || true
    rm -f "$HOME/Library/LaunchAgents/com.research-agent.$j.plist"
  done
fi
"${SSH[@]}" "cd $DIR && PATH=\$HOME/.local/bin:\$PATH PYTHONPATH=src uv run --no-sync python -m research_agent.cli service uninstall >/dev/null 2>&1 || true"

say "Copying data/ (databases, drops, traces)"
rsync -az --exclude 'tick.lock' --exclude 'backups/' --exclude 'logs/' data/ "$PI:$DIR/data/"

say "Starting the jobs on the Pi"
"${SSH[@]}" "RA_DIR=\$HOME/$DIR RA_NO_PULL=1 bash \$HOME/$DIR/scripts/pi-setup.sh"
say "Moved. Check: ssh $PI 'tail -n 20 $DIR/data/logs/tick.log'"
