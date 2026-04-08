#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/home/scratch.shaunakj_other/Development/RL"

export SOURCE_LAUNCHER="${SOURCE_LAUNCHER:-$REPO_ROOT/slurm_submits/run_qwen3_32b_online_dapo_draft3_no_spec_decode_megatron_anchor.sh}"
export TMP_SCRIPT="${TMP_SCRIPT:-/tmp/run_qwen3_32b_online_dapo_draft3_no_spec_decode_megatron_anchor_container.sh}"
export EXPORT_NAME_PREFIX="${EXPORT_NAME_PREFIX:-qwen3_32b_online_dapo_draft3_no_spec_decode_megatron_anchor}"

exec bash "$REPO_ROOT/slurm_submits/fix_container_env_and_run_qwen3_8b_online_dapo_draft3_no_spec_decode_bf16.sh" "$@"
