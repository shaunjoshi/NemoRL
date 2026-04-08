#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/home/scratch.shaunakj_other/Development/RL"
SCR="/home/scratch.shaunakj_other"

# Anchored on the known-good 14B Megatron no-spec launcher settings, but kept
# as a standalone file so the container helper can rewrite .venv paths safely.
CONFIG="${CONFIG:-examples/configs/qwen3-14b_online-dapo_draft3_no_spec_decode_bf16.yaml}"
RUN_STEPS="${RUN_STEPS:-1000000}"
SAVE_PERIOD="${SAVE_PERIOD:-20}"
VAL_AT_START="${VAL_AT_START:-false}"
VAL_PERIOD="${VAL_PERIOD:-10}"
VAL_AT_END="${VAL_AT_END:-false}"
ENABLE_SPEC_DECODE="${ENABLE_SPEC_DECODE:-false}"

SPEC_DRAFT_MODEL="${SPEC_DRAFT_MODEL:-Qwen/Qwen3-0.6B}"
SPEC_TOKENS="${SPEC_TOKENS:-2}"
MEGATRON_TP="${MEGATRON_TP:-4}"
GEN_TP="${GEN_TP:-2}"
DRAFT_TP="${DRAFT_TP:-2}"
GEN_TEMPERATURE="${GEN_TEMPERATURE:-1}"
GEN_TOP_P="${GEN_TOP_P:-1.0}"
GEN_TOP_K="${GEN_TOP_K:-null}"
GEN_MAX_NEW_TOKENS="${GEN_MAX_NEW_TOKENS:-14336}"
MAX_TOTAL_SEQUENCE_LENGTH="${MAX_TOTAL_SEQUENCE_LENGTH:-16384}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.70}"
DATA_MAX_INPUT_SEQ_LENGTH="${DATA_MAX_INPUT_SEQ_LENGTH:-2048}"
NUM_PROMPTS_PER_STEP="${NUM_PROMPTS_PER_STEP:-4}"
NUM_GENERATIONS_PER_PROMPT="${NUM_GENERATIONS_PER_PROMPT:-16}"
TRAIN_GLOBAL_BATCH_SIZE="${TRAIN_GLOBAL_BATCH_SIZE:-32}"
TRAIN_MICRO_BATCH_SIZE="${TRAIN_MICRO_BATCH_SIZE:-1}"
LOGPROB_BATCH_SIZE="${LOGPROB_BATCH_SIZE:-1}"
GENERATION_BATCH_SIZE="${GENERATION_BATCH_SIZE:-2}"
MAKE_SEQUENCE_LENGTH_DIVISIBLE_BY="${MAKE_SEQUENCE_LENGTH_DIVISIBLE_BY:-${MEGATRON_TP}}"
LOGPROB_CHUNK_SIZE="${LOGPROB_CHUNK_SIZE:-2048}"
VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-32}"
MAX_VAL_SAMPLES="${MAX_VAL_SAMPLES:-64}"
MAX_GRAD_NORM="${MAX_GRAD_NORM:-1.0}"
MEGATRON_LR="${MEGATRON_LR:-5.0e-07}"
MEGATRON_MIN_LR="${MEGATRON_MIN_LR:-5.0e-08}"
MEGATRON_WARMUP_ITERS="${MEGATRON_WARMUP_ITERS:-2}"
MEGATRON_WARMUP_INIT="${MEGATRON_WARMUP_INIT:-5.0e-08}"
MEGATRON_WEIGHT_DECAY="${MEGATRON_WEIGHT_DECAY:-0.0}"
MEGATRON_ADAM_EPS="${MEGATRON_ADAM_EPS:-1.0e-08}"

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
export VENV_NAMESPACE="${VENV_NAMESPACE:-qwen3-14b-online-dapo-draft3-no-spec-anchored-${SLURM_JOB_ID:-manual}}"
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

CONFIG_OVERRIDES=(
  "++grpo.max_num_steps=${RUN_STEPS}"
  "++grpo.val_at_start=${VAL_AT_START}"
  "++grpo.val_period=${VAL_PERIOD}"
  "++grpo.val_at_end=${VAL_AT_END}"
  "++grpo.num_prompts_per_step=${NUM_PROMPTS_PER_STEP}"
  "++grpo.num_generations_per_prompt=${NUM_GENERATIONS_PER_PROMPT}"
  "++grpo.val_batch_size=${VAL_BATCH_SIZE}"
  "++grpo.max_val_samples=${MAX_VAL_SAMPLES}"
  "++checkpointing.save_period=${SAVE_PERIOD}"
  "++data.max_input_seq_length=${DATA_MAX_INPUT_SEQ_LENGTH}"
  "++policy.optimizer=null"
  "++policy.scheduler=null"
  "++policy.train_global_batch_size=${TRAIN_GLOBAL_BATCH_SIZE}"
  "++policy.train_micro_batch_size=${TRAIN_MICRO_BATCH_SIZE}"
  "++policy.logprob_batch_size=${LOGPROB_BATCH_SIZE}"
  "++policy.logprob_chunk_size=${LOGPROB_CHUNK_SIZE}"
  "++policy.generation_batch_size=${GENERATION_BATCH_SIZE}"
  "++policy.dynamic_batching.enabled=false"
  "++policy.sequence_packing.enabled=false"
  "++policy.make_sequence_length_divisible_by=${MAKE_SEQUENCE_LENGTH_DIVISIBLE_BY}"
  "++policy.max_grad_norm=${MAX_GRAD_NORM}"
  "++policy.generation.max_new_tokens=${GEN_MAX_NEW_TOKENS}"
  "++policy.max_total_sequence_length=${MAX_TOTAL_SEQUENCE_LENGTH}"
  "++policy.generation.temperature=${GEN_TEMPERATURE}"
  "++policy.generation.top_p=${GEN_TOP_P}"
  "++policy.generation.top_k=${GEN_TOP_K}"
  "++policy.megatron_cfg.tensor_model_parallel_size=${MEGATRON_TP}"
  "++policy.megatron_cfg.defer_fp32_logits=true"
  "++policy.megatron_cfg.optimizer.lr=${MEGATRON_LR}"
  "++policy.megatron_cfg.optimizer.min_lr=${MEGATRON_MIN_LR}"
  "++policy.megatron_cfg.optimizer.weight_decay=${MEGATRON_WEIGHT_DECAY}"
  "++policy.megatron_cfg.optimizer.adam_eps=${MEGATRON_ADAM_EPS}"
  "++policy.megatron_cfg.optimizer.use_precision_aware_optimizer=false"
  "++policy.megatron_cfg.scheduler.lr_warmup_iters=${MEGATRON_WARMUP_ITERS}"
  "++policy.megatron_cfg.scheduler.lr_warmup_init=${MEGATRON_WARMUP_INIT}"
  "++policy.megatron_cfg.scheduler.start_weight_decay=${MEGATRON_WEIGHT_DECAY}"
  "++policy.megatron_cfg.scheduler.end_weight_decay=${MEGATRON_WEIGHT_DECAY}"
  "++policy.generation.vllm_cfg.async_engine=true"
  "++policy.generation.vllm_cfg.enable_vllm_metrics_logger=true"
  "++policy.generation.vllm_cfg.vllm_metrics_logger_interval=0.5"
  "++policy.generation.vllm_cfg.enforce_eager=true"
  "++policy.generation.vllm_cfg.tensor_parallel_size=${GEN_TP}"
  "++policy.generation.vllm_cfg.max_model_len=${MAX_MODEL_LEN}"
  "++policy.generation.vllm_cfg.gpu_memory_utilization=${GPU_MEMORY_UTILIZATION}"
  "++policy.generation.vllm_kwargs.attention_backend=FLASH_ATTN"
)

if [[ "${ENABLE_SPEC_DECODE}" == "true" ]]; then
  CONFIG_OVERRIDES+=(
    "++policy.generation.vllm_kwargs.speculative_config.method=draft_model"
    "++policy.generation.vllm_kwargs.speculative_config.model=${SPEC_DRAFT_MODEL}"
    "++policy.generation.vllm_kwargs.speculative_config.num_speculative_tokens=${SPEC_TOKENS}"
    "++policy.generation.vllm_kwargs.speculative_config.draft_tensor_parallel_size=${DRAFT_TP}"
  )
fi

exec python - \
  --config "$CONFIG" \
  "${CONFIG_OVERRIDES[@]}" \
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
