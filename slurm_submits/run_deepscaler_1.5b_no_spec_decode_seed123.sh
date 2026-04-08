#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/home/scratch.shaunakj_other/Development/RL"
SCR="/home/scratch.shaunakj_other"
# 8K GRPO recipe without speculative decoding.
CONFIG="examples/configs/recipes/llm/grpo-deepscaler-1.5b-8K.yaml"
RUN_STEPS="${RUN_STEPS:-250}"
SAVE_PERIOD="${SAVE_PERIOD:-100}"

source "$REPO_ROOT/.venv/bin/activate"
cd "$REPO_ROOT"

# Clean up state from prior failed interactive runs.
ray stop --force || true
pkill -f "EngineCore_DP0" || true
pkill -f "VllmAsyncGenerationWorker" || true
sleep 5

# Pin runtime behavior (match interactive_submit pattern).
export NEMO_RL_PY_EXECUTABLES_SYSTEM=1
export NRL_FORCE_REBUILD_VENVS=false
export RAY_ENABLE_UV_RUN_RUNTIME_ENV=0
export POLICY_PY="$REPO_ROOT/.venv/bin/python"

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
export TRANSFORMERS_CACHE="$SCR/.cache/hf_user/hub"
export HF_DATASETS_CACHE="$SCR/.cache/hf_json_cache"

# Ray / vLLM / misc.
export RAY_TMPDIR="$SCR/t/ray"
export PYTHONUNBUFFERED=1
export NRL_FORCE_LOCAL_RAY=true
export VLLM_DISABLE_COMPILE_CACHE=1

mkdir -p "$SCR/t" "$SCR/logs" "$SCR/results" "$SCR/t/ray"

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

policy_py = os.environ["POLICY_PY"]
ACTOR_ENVIRONMENT_REGISTRY[
    "nemo_rl.models.policy.workers.dtensor_policy_worker_v2.DTensorPolicyWorkerV2"
] = policy_py
ACTOR_ENVIRONMENT_REGISTRY[
    "nemo_rl.models.policy.workers.dtensor_policy_worker.DTensorPolicyWorker"
] = policy_py

sys.argv = ["examples/run_grpo.py", *sys.argv[1:]]
runpy.run_path("examples/run_grpo.py", run_name="__main__")
PY
