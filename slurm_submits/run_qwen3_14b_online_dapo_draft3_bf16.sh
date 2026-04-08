#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/home/scratch.shaunakj_other/Development/RL"
SCR="/home/scratch.shaunakj_other"

# Qwen3-14B Megatron GRPO config with Eagle draft-model speculative decoding via vLLM.
CONFIG="${CONFIG:-examples/configs/qwen3-14b_online-dapo_draft3_bf16.yaml}"
RUN_STEPS="${RUN_STEPS:-1000000}"
SAVE_PERIOD="${SAVE_PERIOD:-20}"

source "$REPO_ROOT/.venv/bin/activate"
cd "$REPO_ROOT"

# Clean up state from prior failed interactive runs.
ray stop --force || true
pkill -f "EngineCore_DP0" || true
pkill -f "VllmAsyncGenerationWorker" || true
sleep 5

# Pin runtime behavior. This launcher is intended to run inside the repaired
# container environment, so we route all Ray actors through that single Python
# env and avoid per-worker uv rebuilds.
export NEMO_RL_PY_EXECUTABLES_SYSTEM=1
export NRL_FORCE_REBUILD_VENVS=false
export RAY_ENABLE_UV_RUN_RUNTIME_ENV=0
export POLICY_PY_REAL="$REPO_ROOT/.venv/bin/python"
export POLICY_PY="$REPO_ROOT/slurm_submits/python_shims/policy_python.sh"
export VENV_NAMESPACE="${VENV_NAMESPACE:-qwen3-14b-online-dapo-draft3-${SLURM_JOB_ID:-manual}}"
export NEMO_RL_VENV_DIR="$SCR/venvs/$VENV_NAMESPACE"

# Temp / cache dirs on scratch.
export TMPDIR="$SCR/t"
export TMP="$SCR/t"
export TEMP="$SCR/t"
export UV_CACHE_DIR="$SCR/.cache/uv"
export XDG_CACHE_HOME="$SCR/.cache"
export VLLM_CACHE_ROOT="$SCR/.cache/vllm"
export HF_HOME="$SCR/.cache/hf_user"
export HF_HUB_CACHE="$SCR/.cache/hf_user/hub"
export HUGGINGFACE_HUB_CACHE="$SCR/.cache/hf_user/hub"
export HF_DATASETS_CACHE="$SCR/.cache/hf_json_cache"

# Best-effort CUDA toolkit discovery for Megatron / transformer-engine libs.
if [[ -z "${CUDA_HOME:-}" ]]; then
  if command -v nvcc >/dev/null 2>&1; then
    CUDA_HOME="$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")"
  elif [[ -d /usr/local/cuda ]]; then
    CUDA_HOME="/usr/local/cuda"
  elif compgen -G "/usr/local/cuda-*" >/dev/null; then
    CUDA_HOME="$(ls -d /usr/local/cuda-* | sort -V | tail -n 1)"
  fi
  if [[ -n "${CUDA_HOME:-}" ]]; then
    export CUDA_HOME
  fi
fi
if [[ -n "${CUDA_HOME:-}" ]]; then
  export PATH="$CUDA_HOME/bin:$PATH"
fi
cuda_ld_paths=()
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
cuda_ld_existing=()
for path in "${cuda_ld_paths[@]}"; do
  if [[ -d "$path" ]]; then
    cuda_ld_existing+=("$path")
  fi
done
if (( ${#cuda_ld_existing[@]} > 0 )); then
  export LD_LIBRARY_PATH="$(IFS=:; echo "${cuda_ld_existing[*]}")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

# Ray / vLLM / misc.
export RAY_TMPDIR="$SCR/t/ray"
export PYTHONUNBUFFERED=1
export NRL_FORCE_LOCAL_RAY=true
export VLLM_DISABLE_COMPILE_CACHE=1

mkdir -p "$SCR/t" "$SCR/logs" "$SCR/results" "$SCR/t/ray" "$SCR/venvs"

exec python - \
  --config "$CONFIG" \
  "++grpo.max_num_steps=${RUN_STEPS}" \
  "++checkpointing.save_period=${SAVE_PERIOD}" \
  "$@" \
  <<'PY'
import os
import runpy
import sys

from nemo_rl.distributed.ray_actor_environment_registry import ACTOR_ENVIRONMENT_REGISTRY

policy_py = os.environ.get("POLICY_PY")
if policy_py:
    # Keep policy actors on the same repaired interpreter as the launcher.
    ACTOR_ENVIRONMENT_REGISTRY[
        "nemo_rl.models.policy.workers.megatron_policy_worker.MegatronPolicyWorker"
    ] = policy_py
    ACTOR_ENVIRONMENT_REGISTRY[
        "nemo_rl.models.policy.workers.dtensor_policy_worker_v2.DTensorPolicyWorkerV2"
    ] = policy_py
    ACTOR_ENVIRONMENT_REGISTRY[
        "nemo_rl.models.policy.workers.dtensor_policy_worker.DTensorPolicyWorker"
    ] = policy_py

sys.argv = ["examples/run_grpo.py", *sys.argv[1:]]
runpy.run_path("examples/run_grpo.py", run_name="__main__")
PY
