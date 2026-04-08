#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/home/scratch.shaunakj_other/Development/RL"

export SOURCE_LAUNCHER="${SOURCE_LAUNCHER:-$REPO_ROOT/slurm_submits/run_deepscaler_1.5b_8k_spec_decode_seed123.sh}"
export TMP_SCRIPT="${TMP_SCRIPT:-/tmp/run_deepscaler_1.5b_8k_specdecode_container.sh}"
export EXPORT_NAME_PREFIX="${EXPORT_NAME_PREFIX:-specdecode_deepscaler_seed123_8k}"

exec bash "$REPO_ROOT/slurm_submits/fix_container_env_and_run_specdecode_8k.sh" "$@"
