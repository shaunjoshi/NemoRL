#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/home/scratch.shaunakj_other/Development/RL"

export SOURCE_LAUNCHER="${SOURCE_LAUNCHER:-$REPO_ROOT/slurm_submits/run_qwen3_14b_no_spec_decode_signal_seed123.sh}"
export TMP_SCRIPT="${TMP_SCRIPT:-/tmp/run_qwen3_14b_no_spec_decode_signal_container.sh}"
export EXPORT_NAME_PREFIX="${EXPORT_NAME_PREFIX:-nospec_qwen3_14b_signal_seed123}"

exec bash "$REPO_ROOT/slurm_submits/fix_container_env_and_run_specdecode_8k.sh" "$@"
