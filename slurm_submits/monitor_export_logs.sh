#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || $# -gt 5 ]]; then
  echo "usage: $0 EXPORT_ROOT OUTPUT_LOG [INTERVAL_SECONDS] [STDOUT_LINES] [STDERR_LINES]" >&2
  exit 2
fi

EXPORT_ROOT="$1"
OUTPUT_LOG="$2"
INTERVAL_SECONDS="${3:-300}"
STDOUT_LINES="${4:-60}"
STDERR_LINES="${5:-80}"

STDOUT_LOG="$EXPORT_ROOT/launcher.stdout.log"
STDERR_LOG="$EXPORT_ROOT/launcher.stderr.log"

if [[ ! -f "$STDOUT_LOG" || ! -f "$STDERR_LOG" ]]; then
  echo "missing launcher logs under $EXPORT_ROOT" >&2
  exit 1
fi

while true; do
  {
    printf '\n===== %s =====\n' "$(date -Is)"
    printf '[stdout]\n'
    tail -n "$STDOUT_LINES" "$STDOUT_LOG"
    printf '\n[stderr]\n'
    tail -n "$STDERR_LINES" "$STDERR_LOG"
  } >> "$OUTPUT_LOG"
  sleep "$INTERVAL_SECONDS"
done
