#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/home/scratch.shaunakj_other/Development/RL"
SCR="/home/scratch.shaunakj_other"

# Match the 32B resume source used by the earlier colocated resume runs.
RESUME_RUN_ROOT="${RESUME_RUN_ROOT:-/home/scratch.shaunakj_other/runs/nemo_rl_exports/qwen3_32b_online_dapo_draft3_bf16_megatron_anchor_20260317_081849_k2_clean}"
CKPT_DIR="${CKPT_DIR:-$RESUME_RUN_ROOT/checkpoints}"

# This is the total target step count, not "additional steps from the resume point".
RUN_STEPS="${RUN_STEPS:-1000000}"
# Benchmark-friendly defaults. These can still be overridden from the CLI.
VAL_PERIOD="${VAL_PERIOD:-0}"
VAL_AT_START="${VAL_AT_START:-false}"
VAL_AT_END="${VAL_AT_END:-false}"
SAVE_PERIOD="${SAVE_PERIOD:-1000000}"
# Keep 4 GPUs for policy training so the existing Megatron TP=4 layout remains valid.
INFERENCE_NUM_NODES="${INFERENCE_NUM_NODES:-1}"
INFERENCE_GPUS_PER_NODE="${INFERENCE_GPUS_PER_NODE:-4}"

if [[ ! -d "$CKPT_DIR" ]]; then
  echo "ERROR: checkpoint directory not found at $CKPT_DIR" >&2
  exit 1
fi

LATEST_STEP_DIR="$(find "$CKPT_DIR" -maxdepth 1 -mindepth 1 -type d -name 'step_*' | sort -V | tail -n 1 || true)"
if [[ -z "$LATEST_STEP_DIR" ]]; then
  echo "ERROR: no step_* checkpoint directories found in $CKPT_DIR" >&2
  exit 1
fi

RESUME_CONFIG="${RESUME_CONFIG:-$LATEST_STEP_DIR/config.yaml}"
TRAINING_INFO_PATH="${TRAINING_INFO_PATH:-$LATEST_STEP_DIR/training_info.json}"

if [[ ! -f "$RESUME_CONFIG" ]]; then
  echo "ERROR: resume config not found at $RESUME_CONFIG" >&2
  exit 1
fi

if [[ ! -f "$TRAINING_INFO_PATH" ]]; then
  echo "ERROR: training info not found at $TRAINING_INFO_PATH" >&2
  exit 1
fi

source "$REPO_ROOT/.venv/bin/activate"
cd "$REPO_ROOT"

LOG_ROOT_DEFAULT="$(python - "$RESUME_CONFIG" <<'PY'
import re
import sys
from pathlib import Path
import yaml

cfg_path = Path(sys.argv[1])
cfg = yaml.safe_load(cfg_path.read_text())
log_dir = Path(cfg["logger"]["log_dir"])
if re.fullmatch(r"exp_\d+", log_dir.name):
    log_dir = log_dir.parent
print(log_dir)
PY
)"

CURRENT_STEP="$(python - "$TRAINING_INFO_PATH" <<'PY'
import json
import sys
from pathlib import Path

info = json.loads(Path(sys.argv[1]).read_text())
print(int(info["current_step"]))
PY
)"

LOG_ROOT="${LOG_ROOT:-$LOG_ROOT_DEFAULT}"

if (( RUN_STEPS <= CURRENT_STEP )); then
  echo "ERROR: RUN_STEPS=$RUN_STEPS must be greater than current checkpoint step $CURRENT_STEP" >&2
  exit 1
fi

ray stop --force || true
pkill -f "EngineCore_DP0" || true
pkill -f "VllmAsyncGenerationWorker" || true
sleep 5

export NEMO_RL_PY_EXECUTABLES_SYSTEM=1
export NRL_FORCE_REBUILD_VENVS=false
export RAY_ENABLE_UV_RUN_RUNTIME_ENV=0
export POLICY_PY_REAL="$REPO_ROOT/.venv/bin/python"
export POLICY_PY="$REPO_ROOT/slurm_submits/python_shims/policy_python.sh"
export VENV_NAMESPACE="${VENV_NAMESPACE:-qwen3-32b-spec-resume-from-ckpt-noncolocated-${SLURM_JOB_ID:-manual}}"
export NEMO_RL_VENV_DIR="$SCR/venvs/$VENV_NAMESPACE"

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

export RAY_TMPDIR="$SCR/t/ray"
export PYTHONUNBUFFERED=1
export NRL_FORCE_LOCAL_RAY=true
export VLLM_DISABLE_COMPILE_CACHE=1

mkdir -p "$SCR/t" "$SCR/logs" "$SCR/results" "$SCR/t/ray" "$SCR/venvs" "$LOG_ROOT"

echo "[launch] REPO_ROOT=$REPO_ROOT"
echo "[launch] RESUME_CONFIG=$RESUME_CONFIG"
echo "[launch] LOG_ROOT=$LOG_ROOT"
echo "[launch] CKPT_DIR=$CKPT_DIR"
echo "[launch] latest checkpoint=$LATEST_STEP_DIR"
echo "[launch] current checkpoint step=$CURRENT_STEP"
echo "[launch] RUN_STEPS=$RUN_STEPS"
echo "[launch] VAL_PERIOD=$VAL_PERIOD VAL_AT_START=$VAL_AT_START VAL_AT_END=$VAL_AT_END SAVE_PERIOD=$SAVE_PERIOD"
echo "[launch] non-colocated inference: num_nodes=$INFERENCE_NUM_NODES gpus_per_node=$INFERENCE_GPUS_PER_NODE"

BENCHMARK_DEFAULT_OVERRIDES=(
  "++grpo.max_num_steps=${RUN_STEPS}"
  "++grpo.val_period=${VAL_PERIOD}"
  "++grpo.val_at_start=${VAL_AT_START}"
  "++grpo.val_at_end=${VAL_AT_END}"
  "++checkpointing.save_period=${SAVE_PERIOD}"
)

NONCOLOCATED_OVERRIDES=(
  "++policy.generation.colocated.enabled=false"
  "++policy.generation.colocated.resources.num_nodes=${INFERENCE_NUM_NODES}"
  "++policy.generation.colocated.resources.gpus_per_node=${INFERENCE_GPUS_PER_NODE}"
)

RESUME_OVERRIDES=(
  "++checkpointing.checkpoint_dir=${CKPT_DIR}"
  "++logger.log_dir=${LOG_ROOT}"
  # GRPO recomputes Megatron train_iters from grpo.max_num_steps during setup.
  # On resume, that can make the freshly built scheduler disagree with the
  # checkpointed scheduler state before load. Force Megatron to trust the
  # checkpoint scheduler values for resume runs.
  "++policy.megatron_cfg.scheduler.use_checkpoint_opt_param_scheduler=true"
)

# Benchmark defaults go before "$@" so ad-hoc CLI overrides still work.
# Keep the non-colocated and resume-defining overrides last so this wrapper
# always runs against the requested checkpoint with dedicated generation GPUs.
exec python - \
  --config "$RESUME_CONFIG" \
  "${BENCHMARK_DEFAULT_OVERRIDES[@]}" \
  "$@" \
  "${NONCOLOCATED_OVERRIDES[@]}" \
  "${RESUME_OVERRIDES[@]}" \
  <<'PY'
import os
import runpy
import sys

from nemo_rl.distributed.ray_actor_environment_registry import ACTOR_ENVIRONMENT_REGISTRY

policy_py = os.environ.get("POLICY_PY")
if policy_py:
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
