#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/home/scratch.shaunakj_other/Development/RL"

# Full no-validation spec-decode run matching the anchored k3 setup while
# switching to the requested Qwen3.5-4B draft model and an 8-token draft
# length, counting the free token.
export ENABLE_SPEC_DECODE="${ENABLE_SPEC_DECODE:-true}"
export SPEC_TOKENS="${SPEC_TOKENS:-8}"
export VAL_PERIOD="${VAL_PERIOD:-0}"
export VAL_AT_START="${VAL_AT_START:-false}"
export VAL_AT_END="${VAL_AT_END:-false}"
export SAVE_PERIOD="${SAVE_PERIOD:-15}"
export SPEC_DRAFT_MODEL="${SPEC_DRAFT_MODEL:-Qwen/Qwen3.5-4B}"
export CHECKPOINTING_ENABLED="${CHECKPOINTING_ENABLED:-false}"

exec bash "$REPO_ROOT/slurm_submits/run_qwen3_32b_online_dapo_draft3_bf16_megatron_anchor.sh" \
  "++data.validation=null" \
  "$@"
