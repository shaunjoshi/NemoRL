#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/home/scratch.shaunakj_other/Development/RL"

# Fresh-start spec-decode run with a larger speculation window, validation
# disabled, and frequent checkpointing for short controlled tests.
export ENABLE_SPEC_DECODE="${ENABLE_SPEC_DECODE:-true}"
export SPEC_TOKENS="${SPEC_TOKENS:-3}"
export VAL_PERIOD="${VAL_PERIOD:-0}"
export VAL_AT_START="${VAL_AT_START:-false}"
export VAL_AT_END="${VAL_AT_END:-false}"
export SAVE_PERIOD="${SAVE_PERIOD:-10}"

exec bash "$REPO_ROOT/slurm_submits/run_gpt_oss_120b_online_dapo_draft3_bf16_megatron_anchor.sh" \
  "$@"
