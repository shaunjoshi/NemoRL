#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/home/scratch.shaunakj_other/Development/RL"
DIRECT_LAUNCHER="$REPO_ROOT/slurm_submits/run_qwen3_32b_online_dapo_draft3_bf16_megatron_anchor_k3_no_val_no_ckpt_turboquant.sh"
CONTAINER_FIX_LAUNCHER="$REPO_ROOT/slurm_submits/fix_container_env_and_run_qwen3_32b_online_dapo_draft3_bf16_megatron_anchor_k3_no_val_no_ckpt_turboquant.sh"

MODE="${MODE:-direct}"
DRY_RUN=0
PASSTHROUGH_ARGS=()

usage() {
  cat <<'EOF'
Usage:
  bash slurm_submits/launch_qwen3_32b_online_dapo_draft3_bf16_megatron_anchor_k3_no_val_no_ckpt_turboquant.sh [options] [-- extra launcher args]

Options:
  --direct                       Use the normal launcher (default).
  --container-fix                Use the container-repair wrapper first.
  --dry-run                      Print the resolved env + command and exit.
  --run-steps N                  Set RUN_STEPS.
  --spec-tokens N                Set SPEC_TOKENS.
  --enable-spec-decode           Force ENABLE_SPEC_DECODE=true.
  --disable-spec-decode          Force ENABLE_SPEC_DECODE=false.
  --save-period N                Set SAVE_PERIOD.
  --val-period N                 Set VAL_PERIOD.
  --draft-model HF_ID            Set SPEC_DRAFT_MODEL.
  --megatron-tp N                Set MEGATRON_TP.
  --gen-tp N                     Set GEN_TP.
  --draft-tp N                   Set DRAFT_TP.
  --gpu-mem-util FLOAT           Set GPU_MEMORY_UTILIZATION.
  --max-new-tokens N             Set GEN_MAX_NEW_TOKENS.
  --prompts-per-step N           Set NUM_PROMPTS_PER_STEP.
  --gens-per-prompt N            Set NUM_GENERATIONS_PER_PROMPT.
  --train-batch-size N           Set TRAIN_GLOBAL_BATCH_SIZE.
  --generation-batch-size N      Set GENERATION_BATCH_SIZE.
  --config PATH                  Override CONFIG.
  -h, --help                     Show this message.
EOF
}

require_value() {
  local flag="$1"
  local value="${2:-}"

  if [[ -z "$value" ]]; then
    echo "ERROR: $flag requires a value" >&2
    exit 2
  fi
}

print_command() {
  printf '%q ' "$@"
  printf '\n'
}

export ENABLE_SPEC_DECODE="${ENABLE_SPEC_DECODE:-true}"
export RUN_STEPS="${RUN_STEPS:-1000000}"
export SPEC_TOKENS="${SPEC_TOKENS:-3}"
export VAL_PERIOD="${VAL_PERIOD:-0}"
export VAL_AT_START="${VAL_AT_START:-false}"
export VAL_AT_END="${VAL_AT_END:-false}"
export SAVE_PERIOD="${SAVE_PERIOD:-15}"
export CHECKPOINTING_ENABLED="${CHECKPOINTING_ENABLED:-false}"
export SPEC_DRAFT_MODEL="${SPEC_DRAFT_MODEL:-Qwen/Qwen3-0.6B}"
export VLLM_KV_CACHE_DTYPE="${VLLM_KV_CACHE_DTYPE:-turboquant}"
export VLLM_TURBOQUANT_USE_TRITON="${VLLM_TURBOQUANT_USE_TRITON:-1}"
export NRL_VLLM_ASYNC_TIMEOUT_SECONDS="${NRL_VLLM_ASYNC_TIMEOUT_SECONDS:-1800}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --direct)
      MODE="direct"
      shift
      ;;
    --container|--container-fix)
      MODE="container_fix"
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --run-steps)
      require_value "$1" "${2:-}"
      export RUN_STEPS="$2"
      shift 2
      ;;
    --spec-tokens)
      require_value "$1" "${2:-}"
      export SPEC_TOKENS="$2"
      shift 2
      ;;
    --enable-spec-decode)
      export ENABLE_SPEC_DECODE="true"
      shift
      ;;
    --disable-spec-decode|--no-spec-decode)
      export ENABLE_SPEC_DECODE="false"
      shift
      ;;
    --save-period)
      require_value "$1" "${2:-}"
      export SAVE_PERIOD="$2"
      shift 2
      ;;
    --val-period)
      require_value "$1" "${2:-}"
      export VAL_PERIOD="$2"
      shift 2
      ;;
    --draft-model)
      require_value "$1" "${2:-}"
      export SPEC_DRAFT_MODEL="$2"
      shift 2
      ;;
    --megatron-tp)
      require_value "$1" "${2:-}"
      export MEGATRON_TP="$2"
      shift 2
      ;;
    --gen-tp)
      require_value "$1" "${2:-}"
      export GEN_TP="$2"
      shift 2
      ;;
    --draft-tp)
      require_value "$1" "${2:-}"
      export DRAFT_TP="$2"
      shift 2
      ;;
    --gpu-mem-util)
      require_value "$1" "${2:-}"
      export GPU_MEMORY_UTILIZATION="$2"
      shift 2
      ;;
    --max-new-tokens)
      require_value "$1" "${2:-}"
      export GEN_MAX_NEW_TOKENS="$2"
      shift 2
      ;;
    --prompts-per-step)
      require_value "$1" "${2:-}"
      export NUM_PROMPTS_PER_STEP="$2"
      shift 2
      ;;
    --gens-per-prompt)
      require_value "$1" "${2:-}"
      export NUM_GENERATIONS_PER_PROMPT="$2"
      shift 2
      ;;
    --train-batch-size)
      require_value "$1" "${2:-}"
      export TRAIN_GLOBAL_BATCH_SIZE="$2"
      shift 2
      ;;
    --generation-batch-size)
      require_value "$1" "${2:-}"
      export GENERATION_BATCH_SIZE="$2"
      shift 2
      ;;
    --config)
      require_value "$1" "${2:-}"
      export CONFIG="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      PASSTHROUGH_ARGS+=("$@")
      break
      ;;
    *)
      PASSTHROUGH_ARGS+=("$1")
      shift
      ;;
  esac
done

case "$MODE" in
  direct)
    LAUNCHER="$DIRECT_LAUNCHER"
    ;;
  container_fix)
    LAUNCHER="$CONTAINER_FIX_LAUNCHER"
    ;;
  *)
    echo "ERROR: unsupported MODE=$MODE" >&2
    exit 2
    ;;
esac

if [[ ! -f "$LAUNCHER" ]]; then
  echo "ERROR: launcher not found at $LAUNCHER" >&2
  exit 1
fi

echo "[launch helper] mode=$MODE"
echo "[launch helper] launcher=$LAUNCHER"
echo "[launch helper] ENABLE_SPEC_DECODE=$ENABLE_SPEC_DECODE SPEC_TOKENS=$SPEC_TOKENS"
echo "[launch helper] VLLM_KV_CACHE_DTYPE=$VLLM_KV_CACHE_DTYPE"
echo "[launch helper] VLLM_TURBOQUANT_USE_TRITON=$VLLM_TURBOQUANT_USE_TRITON"
echo "[launch helper] CHECKPOINTING_ENABLED=$CHECKPOINTING_ENABLED"
echo "[launch helper] SAVE_PERIOD=$SAVE_PERIOD VAL_PERIOD=$VAL_PERIOD VAL_AT_START=$VAL_AT_START VAL_AT_END=$VAL_AT_END"
echo "[launch helper] RUN_STEPS=${RUN_STEPS:-launcher_default}"
echo "[launch helper] SPEC_DRAFT_MODEL=${SPEC_DRAFT_MODEL:-launcher_default}"
echo "[launch helper] MEGATRON_TP=${MEGATRON_TP:-launcher_default} GEN_TP=${GEN_TP:-launcher_default} DRAFT_TP=${DRAFT_TP:-launcher_default}"
echo "[launch helper] NUM_PROMPTS_PER_STEP=${NUM_PROMPTS_PER_STEP:-launcher_default} NUM_GENERATIONS_PER_PROMPT=${NUM_GENERATIONS_PER_PROMPT:-launcher_default}"

if (( ${#PASSTHROUGH_ARGS[@]} > 0 )); then
  echo "[launch helper] extra args:"
  print_command "${PASSTHROUGH_ARGS[@]}"
fi

if (( DRY_RUN )); then
  print_command bash "$LAUNCHER" "${PASSTHROUGH_ARGS[@]}"
  exit 0
fi

exec bash "$LAUNCHER" "${PASSTHROUGH_ARGS[@]}"
