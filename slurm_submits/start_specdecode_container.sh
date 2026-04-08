#!/usr/bin/env bash
set -euo pipefail

IMAGE_TAR="/home/scratch.shaunakj_other/Development/nemo-rl-specdecode-vllm015.tar"
IMAGE_NAME="nemo-rl:specdecode-vllm015"
CONTAINER_NAME="nemo-rl-specdecode-src"
REPO_ROOT="/home/scratch.shaunakj_other/Development/RL"
NODE_HOME="/home/scratch.shaunakj_other/.local/node/current"
NPM_PREFIX="/home/scratch.shaunakj_other/.npm-global"
NPM_CACHE="/home/scratch.shaunakj_other/.npm-cache"
CODEX_HOME="/home/scratch.shaunakj_other/.codex"
CONTAINER_PATH="$NODE_HOME/bin:$NPM_PREFIX/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
LEGACY_CODEX_BIN_DIR="/home/shaunakj/bin"
HOST_LOG_COPY_ROOT="$REPO_ROOT/runs/container_log_copies"
RUNS_ROOT="/home/scratch.shaunakj_other/runs"

ensure_host_log_copy_root() {
  mkdir -p "$HOST_LOG_COPY_ROOT"
  chmod 1777 "$HOST_LOG_COPY_ROOT"
}

ensure_host_runs_root() {
  mkdir -p "$RUNS_ROOT"
}

create_container() {
  docker run -d \
    --name "$CONTAINER_NAME" \
    --gpus all \
    --ipc=host \
    --network host \
    -e NODE_HOME="$NODE_HOME" \
    -e NPM_CONFIG_PREFIX="$NPM_PREFIX" \
    -e NPM_CONFIG_CACHE="$NPM_CACHE" \
    -e CODEX_HOME="$CODEX_HOME" \
    -e PATH="$CONTAINER_PATH" \
    -v "$REPO_ROOT:$REPO_ROOT" \
    -v "$RUNS_ROOT:$RUNS_ROOT" \
    -v "$NODE_HOME:$NODE_HOME:ro" \
    -v "$NPM_PREFIX:$NPM_PREFIX:ro" \
    -v "$NPM_CACHE:$NPM_CACHE" \
    -v "$CODEX_HOME:$CODEX_HOME" \
    -w "$REPO_ROOT" \
    "$IMAGE_NAME" \
    sleep infinity >/dev/null
}

container_has_codex() {
  docker exec "$CONTAINER_NAME" /bin/bash -lc 'codex --version >/dev/null 2>&1'
}

container_has_legacy_codex_config() {
  docker inspect "$CONTAINER_NAME" --format '{{json .Mounts}} {{json .Config.Env}}' | grep -Fq "$LEGACY_CODEX_BIN_DIR"
}

container_has_runs_mount() {
  docker inspect "$CONTAINER_NAME" --format '{{json .Mounts}}' | grep -Fq "\"Source\":\"$RUNS_ROOT\""
}

if ! command -v docker >/dev/null 2>&1; then
  echo "docker is not available on PATH" >&2
  exit 1
fi

for required_path in \
  "$NODE_HOME/bin/node" \
  "$NPM_PREFIX/bin/codex"
do
  if [[ ! -e "$required_path" ]]; then
    echo "Required Codex dependency not found at $required_path" >&2
    exit 1
  fi
done

ensure_host_log_copy_root
ensure_host_runs_root

if ! docker image inspect "$IMAGE_NAME" >/dev/null 2>&1; then
  if [[ ! -f "$IMAGE_TAR" ]]; then
    echo "Image tar not found at $IMAGE_TAR" >&2
    exit 1
  fi
  echo "[1/3] Loading Docker image from $IMAGE_TAR"
  docker load -i "$IMAGE_TAR"
fi

if docker container inspect "$CONTAINER_NAME" >/dev/null 2>&1; then
  if container_has_legacy_codex_config; then
    echo "[2/3] Recreating container $CONTAINER_NAME with updated Codex mounts"
    docker rm -f "$CONTAINER_NAME" >/dev/null
    create_container
  elif ! container_has_runs_mount; then
    echo "[2/3] Recreating container $CONTAINER_NAME with host runs mount"
    docker rm -f "$CONTAINER_NAME" >/dev/null
    create_container
  elif [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME")" == "true" ]]; then
    echo "[2/3] Reusing running container $CONTAINER_NAME"
  else
    echo "[2/3] Starting existing container $CONTAINER_NAME"
    if ! docker start "$CONTAINER_NAME" >/dev/null; then
      echo "[2/3] Recreating container $CONTAINER_NAME after failed start"
      docker rm -f "$CONTAINER_NAME" >/dev/null
      create_container
    fi
  fi

  if ! container_has_codex; then
    echo "[2/3] Recreating container $CONTAINER_NAME with Codex mounted"
    docker rm -f "$CONTAINER_NAME" >/dev/null
    create_container
  fi
else
  echo "[2/3] Creating container $CONTAINER_NAME"
  create_container
fi

echo "[3/3] Entering container $CONTAINER_NAME"
echo "Inside the container, run one of:"
echo "  bash $REPO_ROOT/slurm_submits/fix_container_env_and_run_specdecode_8k.sh"
echo "  bash $REPO_ROOT/slurm_submits/fix_container_env_and_run_no_spec_decode.sh"
echo "  codex"
exec docker exec -it "$CONTAINER_NAME" /bin/bash
