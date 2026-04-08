#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/home/scratch.shaunakj_other/Development/RL"

export SOURCE_LAUNCHER="${SOURCE_LAUNCHER:-$REPO_ROOT/slurm_submits/run_qwen3_32b_online_dapo_draft3_bf16_megatron_anchor_k3_no_val_no_ckpt_turboquant.sh}"
export TMP_SCRIPT="${TMP_SCRIPT:-/tmp/run_qwen3_32b_online_dapo_draft3_bf16_megatron_anchor_k3_no_val_no_ckpt_turboquant_container.sh}"
export EXPORT_NAME_PREFIX="${EXPORT_NAME_PREFIX:-qwen3_32b_online_dapo_draft3_bf16_megatron_anchor_k3_no_val_no_ckpt_turboquant}"
export RUN_STEPS="${RUN_STEPS:-1000000}"

exec bash "$REPO_ROOT/slurm_submits/fix_container_env_and_run_gpt_oss_120b_online_dapo_draft3_bf16_megatron_anchor_k3_no_val_no_ckpt.sh" "$@"
