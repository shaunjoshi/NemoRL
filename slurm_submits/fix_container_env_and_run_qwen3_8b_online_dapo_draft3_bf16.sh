#!/usr/bin/env bash
set -eEuo pipefail
trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: ${BASH_COMMAND}" >&2; exit "$rc"' ERR

REPO_ROOT="/home/scratch.shaunakj_other/Development/RL"
TE_COMMIT="${TE_COMMIT:-70f536662ae10a62a54f4ed1ba92e3314c5cfd69}"

source /opt/nemo_rl_venv/bin/activate
echo "[qwen3 spec fix] activated /opt/nemo_rl_venv"

timestamp() {
  date '+%Y-%m-%d %H:%M:%S'
}

log_progress() {
  echo "[$(timestamp)] [qwen3 spec fix] $*"
}

run_progress_step() {
  local label="$1"
  shift
  local start_ts end_ts elapsed

  start_ts=$(date +%s)
  log_progress "START: $label"
  "$@"
  end_ts=$(date +%s)
  elapsed=$((end_ts - start_ts))
  log_progress "DONE: $label (${elapsed}s)"
}

run_optional_progress_step() {
  local label="$1"
  shift
  local start_ts end_ts elapsed rc

  start_ts=$(date +%s)
  log_progress "START: $label"
  if "$@"; then
    end_ts=$(date +%s)
    elapsed=$((end_ts - start_ts))
    log_progress "DONE: $label (${elapsed}s)"
    return 0
  fi

  rc=$?
  end_ts=$(date +%s)
  elapsed=$((end_ts - start_ts))
  log_progress "WARN: $label failed with exit ${rc}; continuing (${elapsed}s)"
  return 0
}

ensure_cuda_toolchain() {
  local extra_path_entries=(
    "/root/.local/bin"
    "/usr/local/nvidia/bin"
    "/usr/local/cuda/bin"
    "/usr/local/mpi/bin"
    "/usr/local/ucx/bin"
    "/opt/amazon/efa/bin"
  )
  local path_with_sentinels=":$PATH:"
  local entry

  for entry in "${extra_path_entries[@]}"; do
    [[ -d "$entry" ]] || continue
    if [[ "$path_with_sentinels" != *":$entry:"* ]]; then
      PATH="$entry:$PATH"
      path_with_sentinels=":$PATH:"
    fi
  done

  if [[ -z "${CUDA_HOME:-}" ]]; then
    if command -v nvcc >/dev/null 2>&1; then
      CUDA_HOME="$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")"
    elif [[ -d /usr/local/cuda ]]; then
      CUDA_HOME="/usr/local/cuda"
    elif compgen -G "/usr/local/cuda-*" >/dev/null; then
      CUDA_HOME="$(ls -d /usr/local/cuda-* | sort -V | tail -n 1)"
    fi
    export CUDA_HOME
  fi

  if command -v nvcc >/dev/null 2>&1; then
    export CUDACXX="$(readlink -f "$(command -v nvcc)")"
    export CMAKE_CUDA_COMPILER="$CUDACXX"
  fi

  if [[ -n "${CUDA_HOME:-}" && ":$PATH:" != *":$CUDA_HOME/bin:"* ]]; then
    PATH="$CUDA_HOME/bin:$PATH"
  fi

  local cuda_ld_paths=()
  if [[ -n "${CUDA_HOME:-}" ]]; then
    cuda_ld_paths+=(
      "$CUDA_HOME/targets/x86_64-linux/lib"
      "$CUDA_HOME/lib64"
      "$CUDA_HOME/lib"
    )
  fi
  cuda_ld_paths+=(
    "/usr/local/nvidia/lib64"
    "/usr/local/nvidia/lib"
    "/usr/lib/x86_64-linux-gnu"
  )

  local existing_ld=":${LD_LIBRARY_PATH:-}:"
  for entry in "${cuda_ld_paths[@]}"; do
    [[ -d "$entry" ]] || continue
    if [[ "$existing_ld" != *":$entry:"* ]]; then
      LD_LIBRARY_PATH="$entry${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
      existing_ld=":${LD_LIBRARY_PATH:-}:"
    fi
  done

  export PATH
  export LD_LIBRARY_PATH
}

stage_local_python_package() {
  local src_root="$1"
  local staged_root="$2"

  rm -rf "$staged_root"
  mkdir -p "$(dirname "$staged_root")"
  cp -a "$src_root" "$staged_root"
  printf '%s\n' "$staged_root"
}

have_megatron_stack() {
  PYTHONPATH="$REPO_ROOT/slurm_submits/python_shims${PYTHONPATH:+:$PYTHONPATH}" python - <<'PY'
import importlib

failed = []


def check_import(name):
    try:
        importlib.import_module(name)
    except Exception as e:
        failed.append(f"{name}: {type(e).__name__}: {e}")
for name in [
    "modelopt.torch.distill",
]:
    check_import(name)

try:
    te = importlib.import_module("transformer_engine")
    te_pytorch = importlib.import_module("transformer_engine.pytorch")
    if not hasattr(te, "pytorch"):
        te.pytorch = te_pytorch
    elif te.pytorch is not te_pytorch:
        te.pytorch = te_pytorch
except Exception as e:
    failed.append(f"transformer_engine: {type(e).__name__}: {e}")

for name in [
    "megatron.core.extensions.transformer_engine",
    "megatron.core",
    "megatron.bridge.training.checkpointing",
]:
    check_import(name)

if failed:
    print("Megatron stack import check failed:")
    for item in failed:
        print(f"  - {item}")
    raise SystemExit(1)
PY
}

ensure_cuda_toolchain

echo "[qwen3 spec fix] checking Megatron stack"
if ! have_megatron_stack; then
  echo "[qwen3 spec fix] repairing Megatron stack"
  repair_root="${MEGATRON_REPAIR_ROOT:-/tmp/qwen3_megatron_stack}"
  log_progress "staging Megatron-LM into $repair_root/Megatron-LM"
  staged_megatron_lm="$(stage_local_python_package \
    "$REPO_ROOT/3rdparty/Megatron-LM-workspace/Megatron-LM" \
    "$repair_root/Megatron-LM")"
  log_progress "staging Megatron-Bridge into $repair_root/Megatron-Bridge"
  staged_megatron_bridge="$(stage_local_python_package \
    "$REPO_ROOT/3rdparty/Megatron-Bridge-workspace/Megatron-Bridge" \
    "$repair_root/Megatron-Bridge")"
  # Keep TE aligned with the repo's cu12 torch stack. Letting the local
  # Megatron packages resolve deps themselves can pull a CUDA-incompatible TE.
  # Build TE from source against the active torch runtime instead.
  run_optional_progress_step \
    "uninstalling megatron-core and megatron-bridge" \
    python -m pip uninstall -y megatron-core megatron-bridge
  run_optional_progress_step \
    "uninstalling transformer-engine packages" \
    python -m pip uninstall -y \
    transformer-engine transformer-engine-cu12 transformer-engine-cu13 transformer-engine-torch
  run_optional_progress_step \
    "upgrading onnxscript" \
    python -m pip install --no-cache-dir --upgrade "onnxscript"
  run_progress_step \
    "installing nvidia-mathdx and nvidia-modelopt" \
    python -m pip install --no-cache-dir --upgrade \
    "nvidia-mathdx==25.1.1" \
    "nvidia-modelopt[torch]>=0.37.0"
  unset PIP_CONSTRAINT || true
  # TE release_v2.9 strips "100" out of CMAKE_CUDA_ARCHITECTURES for special
  # Blackwell handling. If 100 is the only entry, CMake sees an empty target
  # architecture list and errors. Keep one standard arch alongside 100.
  run_progress_step \
    "building TransformerEngine from source (this is the slow step)" \
    env \
    NVTE_CUDA_ARCHS="${NVTE_CUDA_ARCHS:-90;100}" \
    NVTE_BUILD_THREADS_PER_JOB="${NVTE_BUILD_THREADS_PER_JOB:-8}" \
    NVTE_FRAMEWORK=pytorch \
    python -m pip install -v --no-cache-dir --force-reinstall --no-build-isolation --no-deps \
    "transformer-engine[pytorch] @ git+https://github.com/NVIDIA/TransformerEngine.git@${TE_COMMIT}"
  run_progress_step \
    "installing staged Megatron-LM" \
    python -m pip install --no-cache-dir --no-build-isolation --no-deps \
    "$staged_megatron_lm"
  run_progress_step \
    "installing staged Megatron-Bridge" \
    python -m pip install --no-cache-dir --no-build-isolation --no-deps \
    "$staged_megatron_bridge"
fi

echo "[qwen3 spec fix] re-checking Megatron stack"
if ! have_megatron_stack; then
  echo "WARNING: Megatron stack check is still degraded after container repair; continuing with launcher shim" >&2
fi

export SOURCE_LAUNCHER="${SOURCE_LAUNCHER:-$REPO_ROOT/slurm_submits/run_qwen3_8b_online_dapo_draft3_bf16.sh}"
export TMP_SCRIPT="${TMP_SCRIPT:-/tmp/run_qwen3_8b_online_dapo_draft3_bf16_container.sh}"
export EXPORT_NAME_PREFIX="${EXPORT_NAME_PREFIX:-qwen3_8b_online_dapo_draft3_bf16}"
export COPY_LAUNCHER_LOGS_EVERY_15M="${COPY_LAUNCHER_LOGS_EVERY_15M:-1}"
export LOG_COPY_SCRIPT="${LOG_COPY_SCRIPT:-$REPO_ROOT/slurm_submits/copy_container_log_every_15m.sh}"
export LOG_COPY_DEST_ROOT="${LOG_COPY_DEST_ROOT:-$REPO_ROOT/runs/container_log_copies}"

echo "[qwen3 spec fix] handing off to common container launcher"
exec bash "$REPO_ROOT/slurm_submits/fix_container_env_and_run_specdecode_8k.sh" "$@"
