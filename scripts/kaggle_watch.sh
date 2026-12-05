#!/usr/bin/env bash
# Watch a Kaggle kernel and notify on RUNNING / COMPLETE / ERROR transitions.
#
# Usage:
#   scripts/kaggle_watch.sh                 # poll forever (45s) in foreground
#   setsid scripts/kaggle_watch.sh &        # detached background watcher
#   scripts/kaggle_watch.sh --once          # print current status, no poll
#
# Environment:
#   ONB_KERNEL          kernel ref (default: jrvrc123/onb-auto-runner)
#   ONB_KAGGLE_OUT      output dir (default: <repo>/kaggle_out)
#   ONB_WATCH_LOG       transition log (default: /tmp/onb_kernel_watch.log)
#   ONB_WATCH_STATUS    latest-status file (default: /tmp/onb_kernel_status.txt)
#   ONB_NOTIFY_WEBHOOK  Slack/Discord/ntfy webhook URL (optional)
#   ONB_NTFY_TOPIC      ntfy.sh topic, e.g. "onb-abc123" (optional)
#   POLL_SECS           poll interval (default: 45; keep >= 30 to avoid rate limits)
#   KAGGLE_BIN          kaggle executable (default: <repo>/.venv/bin/kaggle or PATH)
#
# Notifications carry both Slack's {"text": ...} and Discord's {"content": ...} keys, so the
# same ONB_NOTIFY_WEBHOOK works for either. ntfy.sh is used when ONB_NTFY_TOPIC is set.
set -u

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)

KERNEL=${ONB_KERNEL:-jrvrc123/onb-auto-runner}
POLL_SECS=${POLL_SECS:-45}
OUT_DIR=${ONB_KAGGLE_OUT:-$REPO_ROOT/kaggle_out}
LOG=${ONB_WATCH_LOG:-/tmp/onb_kernel_watch.log}
STATUS_FILE=${ONB_WATCH_STATUS:-/tmp/onb_kernel_status.txt}

if [ -n "${KAGGLE_BIN:-}" ]; then
  KAGGLE=$KAGGLE_BIN
elif [ -x "$REPO_ROOT/.venv/bin/kaggle" ]; then
  KAGGLE=$REPO_ROOT/.venv/bin/kaggle
else
  KAGGLE=$(command -v kaggle || true)
fi
if [ -z "${KAGGLE:-}" ]; then
  echo "kaggle CLI not found; set KAGGLE_BIN." >&2
  exit 1
fi

ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }

notify() {
  local msg="$1"
  if [ -n "${ONB_NOTIFY_WEBHOOK:-}" ]; then
    curl -sS -X POST -H "Content-Type: application/json" \
      -d "$(jq -nc --arg t "$msg" '{text:$t, content:$t}')" \
      "$ONB_NOTIFY_WEBHOOK" >/dev/null 2>&1 || true
  fi
  if [ -n "${ONB_NTFY_TOPIC:-}" ]; then
    curl -sS -X POST -H "Title: ONB Kaggle" -H "Tags: neural_bus" \
      -d "$msg" "https://ntfy.sh/$ONB_NTFY_TOPIC" >/dev/null 2>&1 || true
  fi
}

read_status() {
  local raw st
  raw=$("$KAGGLE" kernels status "$KERNEL" 2>/dev/null | tail -1)
  st=$(printf '%s' "$raw" | sed -nE 's/.*KernelWorkerStatus\.([A-Z_]+).*/\1/p')
  if [ -z "$st" ]; then
    st=$(printf '%s' "$raw" | tr -d '\r' | awk '{print $NF}')
  fi
  [ -z "$st" ] && st="UNKNOWN"
  printf '%s' "$st"
}

pull_outputs() {
  rm -rf "$OUT_DIR"
  "$KAGGLE" kernels output "$KERNEL" -p "$OUT_DIR" >/dev/null 2>&1 || true
}

log_tail() {
  local n="${1:-60}"
  { echo "----- run.log tail -----"; tail -n "$n" "$OUT_DIR/run.log" 2>/dev/null; } >> "$LOG" 2>&1
}

if [ "${1:-}" = "--once" ]; then
  echo "$(read_status)"
  exit 0
fi

prev=""
echo "$(ts) watcher start kernel=$KERNEL poll=${POLL_SECS}s" >> "$LOG"

while true; do
  st=$(read_status)

  if [ "$st" != "$prev" ]; then
    printf '%s %s\n' "$(ts)" "$st" >> "$LOG"
    case "$st" in
      RUNNING*)
        notify "[ONB] Kaggle run STARTED at $(ts) ($KERNEL)"
        ;;
      COMPLETE)
        pull_outputs
        log_tail 60
        notify "[ONB] Kaggle run COMPLETE at $(ts). Output: $OUT_DIR"
        ;;
      ERROR|FAILED|CANCELED|CANCELLED)
        pull_outputs
        log_tail 80
        notify "[ONB] Kaggle run $st at $(ts). Output: $OUT_DIR"
        ;;
    esac
    prev="$st"
  fi

  printf '%s %s\n' "$(ts)" "$st" > "$STATUS_FILE"
  sleep "$POLL_SECS"
done