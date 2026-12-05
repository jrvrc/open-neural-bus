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
# Auto-continue (local only; triggered on a terminal state after a run was seen active):
#   ONB_OPENCODE           1 to launch `opencode run` (default: 0)
#   ONB_OPENCODE_BIN       opencode executable (default: opencode on PATH)
#   ONB_OPENCODE_PROMPT    prompt passed to opencode (default: read summary/run.log, continue)
#   ONB_OPENCODE_MODEL     optional model, provider/model
#   ONB_OPENCODE_AUTO      1 to pass --auto (default: 1; auto-approves tools - dangerous)
#   ONB_OPENCODE_FORCE     1 to launch even if the run was already terminal at watch start
#   ONB_OPENCODE_LOG_DIR   log dir (default: /tmp/onb_opencode)
#   ONB_OPENCODE_LOCK      lock dir (default: /tmp/onb_opencode.lockdir)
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

launch_opencode() {
  local status="$1"
  [ "${ONB_OPENCODE:-0}" = "1" ] || return 0

  local bin="${ONB_OPENCODE_BIN:-}"
  if [ -z "$bin" ]; then bin=$(command -v opencode || true); fi
  if [ -z "$bin" ]; then
    echo "$(ts) opencode not found; skip auto-continue" >> "$LOG"
    return 0
  fi

  local logdir="${ONB_OPENCODE_LOG_DIR:-/tmp/onb_opencode}"
  local lockdir="${ONB_OPENCODE_LOCK:-/tmp/onb_opencode.lockdir}"
  local prompt="${ONB_OPENCODE_PROMPT:-Read summary.txt and kaggle_out/run.log (or .onb/kaggle_run.log after git pull), then continue the ONB roadmap from the Next Actions section. Follow AGENTS.md; do not merge to main.}"
  local model="${ONB_OPENCODE_MODEL:-}"
  local auto="${ONB_OPENCODE_AUTO:-1}"
  mkdir -p "$logdir" || true

  if ! mkdir "$lockdir" 2>/dev/null; then
    local lpid=""
    lpid=$(cat "$lockdir/pid" 2>/dev/null || true)
    if [ -n "$lpid" ] && kill -0 "$lpid" 2>/dev/null; then
      echo "$(ts) opencode already running (pid $lpid); skip auto-continue" >> "$LOG"
      return 0
    fi
    rm -rf "$lockdir"
    if ! mkdir "$lockdir" 2>/dev/null; then
      echo "$(ts) could not acquire opencode lock; skip auto-continue" >> "$LOG"
      return 0
    fi
  fi

  local out="$logdir/opencode_$(date -u +%Y%m%dT%H%M%SZ)_${status}.log"
  (
    export ONB_OC_BIN="$bin" ONB_OC_DIR="$REPO_ROOT" ONB_OC_PROMPT="$prompt" \
           ONB_OC_MODEL="$model" ONB_OC_AUTO="$auto" ONB_OC_LOCK="$lockdir"
    if command -v setsid >/dev/null 2>&1; then
      exec setsid bash -c '
        set -u
        printf "%s\n" "$$" > "$ONB_OC_LOCK/pid"
        trap '"'"'rm -rf "$ONB_OC_LOCK"'"'"' EXIT
        cd "$ONB_OC_DIR" || exit 1
        args=(run --dir "$ONB_OC_DIR")
        [ "$ONB_OC_AUTO" = "1" ] && args+=(--auto)
        [ -n "$ONB_OC_MODEL" ] && args+=(--model "$ONB_OC_MODEL")
        args+=("$ONB_OC_PROMPT")
        "$ONB_OC_BIN" "${args[@]}"
      '
    else
      exec nohup bash -c '
        set -u
        printf "%s\n" "$$" > "$ONB_OC_LOCK/pid"
        trap '"'"'rm -rf "$ONB_OC_LOCK"'"'"' EXIT
        cd "$ONB_OC_DIR" || exit 1
        args=(run --dir "$ONB_OC_DIR")
        [ "$ONB_OC_AUTO" = "1" ] && args+=(--auto)
        [ -n "$ONB_OC_MODEL" ] && args+=(--model "$ONB_OC_MODEL")
        args+=("$ONB_OC_PROMPT")
        "$ONB_OC_BIN" "${args[@]}"
      '
    fi
  ) >>"$out" 2>&1 &
  local launcher_pid=$!

  sleep 1
  local cpid=""
  cpid=$(cat "$lockdir/pid" 2>/dev/null || true)
  if [ -n "$cpid" ] && kill -0 "$cpid" 2>/dev/null; then
    echo "$(ts) launched opencode status=$status pid=$cpid log=$out" >> "$LOG"
    notify "[ONB] launching opencode locally (status=$status). Log: $out"
  else
    echo "$(ts) opencode launcher exited immediately (status=$status); see $out" >> "$LOG"
    rm -rf "$lockdir"
    kill "$launcher_pid" 2>/dev/null || true
  fi
}

if [ "${1:-}" = "--once" ]; then
  echo "$(read_status)"
  exit 0
fi

prev=""
started=0
echo "$(ts) watcher start kernel=$KERNEL poll=${POLL_SECS}s" >> "$LOG"

while true; do
  st=$(read_status)

  if [ "$st" != "$prev" ]; then
    printf '%s %s\n' "$(ts)" "$st" >> "$LOG"
    case "$st" in
      QUEUED*|PENDING*)
        started=1
        ;;
      RUNNING*)
        started=1
        notify "[ONB] Kaggle run STARTED at $(ts) ($KERNEL)"
        ;;
      COMPLETE)
        pull_outputs
        log_tail 60
        notify "[ONB] Kaggle run COMPLETE at $(ts). Output: $OUT_DIR"
        if [ "$started" = "1" ] || [ "${ONB_OPENCODE_FORCE:-0}" = "1" ]; then
          launch_opencode "$st"
        fi
        ;;
      ERROR|FAILED|CANCELED|CANCELLED)
        pull_outputs
        log_tail 80
        notify "[ONB] Kaggle run $st at $(ts). Output: $OUT_DIR"
        if [ "$started" = "1" ] || [ "${ONB_OPENCODE_FORCE:-0}" = "1" ]; then
          launch_opencode "$st"
        fi
        ;;
    esac
    prev="$st"
  fi

  printf '%s %s\n' "$(ts)" "$st" > "$STATUS_FILE"
  sleep "$POLL_SECS"
done