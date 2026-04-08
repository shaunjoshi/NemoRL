#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/home/scratch.shaunakj_other/Development/RL"

# Lower-memory spec-decode run for Qwen3-32B using a Qwen3-4B draft model.
# Uses num_speculative_tokens=7, which gives an 8-token effective decode window
# including the verifier/free token in the current vLLM stack.
export ENABLE_SPEC_DECODE="${ENABLE_SPEC_DECODE:-true}"
export SPEC_TOKENS="${SPEC_TOKENS:-7}"
export VAL_PERIOD="${VAL_PERIOD:-0}"
export VAL_AT_START="${VAL_AT_START:-false}"
export VAL_AT_END="${VAL_AT_END:-false}"
export SAVE_PERIOD="${SAVE_PERIOD:-15}"
export SPEC_DRAFT_MODEL="${SPEC_DRAFT_MODEL:-Qwen/Qwen3-4B}"
export CHECKPOINTING_ENABLED="${CHECKPOINTING_ENABLED:-false}"
export GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.55}"
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
export MAX_TOTAL_SEQUENCE_LENGTH="${MAX_TOTAL_SEQUENCE_LENGTH:-8192}"
export GEN_MAX_NEW_TOKENS="${GEN_MAX_NEW_TOKENS:-6144}"
export DATA_MAX_INPUT_SEQ_LENGTH="${DATA_MAX_INPUT_SEQ_LENGTH:-1024}"

exec bash "$REPO_ROOT/slurm_submits/run_qwen3_32b_online_dapo_draft3_bf16_megatron_anchor.sh" \
  "++data.validation=null" \
  "++grpo.overlong_filtering=true" \
  "$@"
