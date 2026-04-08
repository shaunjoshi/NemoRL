#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
CONTAINER_NAME="${CONTAINER_NAME:-nemo-rl-specdecode-src}"
INTERVAL_SECONDS="${INTERVAL_SECONDS:-900}"
DEST_ROOT="${DEST_ROOT:-$REPO_ROOT/runs/container_log_copies}"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <container_log_file>" >&2
  exit 1
fi

SOURCE_FILE="$1"
RUN_DIR_BASENAME="$(basename "$(dirname "$SOURCE_FILE")")"
DEST_DIR="$DEST_ROOT/$RUN_DIR_BASENAME"
STDOUT_DEST="$DEST_DIR/$(basename "$SOURCE_FILE")"

STDERR_SOURCE="$SOURCE_FILE"
if [[ "$STDERR_SOURCE" == *"launcher.stdout.log" ]]; then
  STDERR_SOURCE="${STDERR_SOURCE%launcher.stdout.log}launcher.stderr.log"
fi
STDERR_DEST="$DEST_DIR/$(basename "$STDERR_SOURCE")"

mkdir -p "$DEST_DIR"

docker_copy_available() {
  command -v docker >/dev/null 2>&1 && [[ -S /var/run/docker.sock ]]
}

copy_file() {
  local src="$1"
  local dest="$2"
  local tmp="${dest}.tmp"

  if docker_copy_available; then
    if docker exec "$CONTAINER_NAME" test -f "$src"; then
      docker cp "$CONTAINER_NAME:$src" "$tmp"
      mv "$tmp" "$dest"
      echo "[$(date '+%F %T %Z')] copied $src -> $dest (docker)"
    else
      echo "[$(date '+%F %T %Z')] missing $src in $CONTAINER_NAME"
    fi
  elif [[ -f "$src" ]]; then
    cp "$src" "$tmp"
    mv "$tmp" "$dest"
    echo "[$(date '+%F %T %Z')] copied $src -> $dest (local)"
  else
    echo "[$(date '+%F %T %Z')] missing local file $src"
  fi
}

echo "[$(date '+%F %T %Z')] starting 15-minute copy loop"
if docker_copy_available; then
  echo "copy_mode=docker"
  echo "container=$CONTAINER_NAME"
else
  echo "copy_mode=local"
fi
echo "source_stdout=$SOURCE_FILE"
echo "source_stderr=$STDERR_SOURCE"
echo "dest_dir=$DEST_DIR"

while true; do
  copy_file "$SOURCE_FILE" "$STDOUT_DEST"
  if [[ "$STDERR_SOURCE" != "$SOURCE_FILE" ]]; then
    copy_file "$STDERR_SOURCE" "$STDERR_DEST"
  fi
  sleep "$INTERVAL_SECONDS"
done
