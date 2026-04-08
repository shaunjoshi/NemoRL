#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/home/scratch.shaunakj_other/Development/RL"

export SOURCE_LAUNCHER="${SOURCE_LAUNCHER:-$REPO_ROOT/slurm_submits/run_qwen3_32b_online_dapo_draft3_bf16_megatron_anchor_k4_no_val_ckpt10.sh}"
export TMP_SCRIPT="${TMP_SCRIPT:-/tmp/run_qwen3_32b_online_dapo_draft3_bf16_megatron_anchor_k4_no_val_ckpt10_container.sh}"
export EXPORT_NAME_PREFIX="${EXPORT_NAME_PREFIX:-qwen3_32b_online_dapo_draft3_bf16_megatron_anchor_k4_no_val_ckpt10}"

exec bash "$REPO_ROOT/slurm_submits/fix_container_env_and_run_qwen3_8b_online_dapo_draft3_bf16.sh" "$@"
