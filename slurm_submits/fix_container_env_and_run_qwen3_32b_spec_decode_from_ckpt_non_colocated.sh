#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/home/scratch.shaunakj_other/Development/RL"
DEFAULT_RESUME_RUN_ROOT="/home/scratch.shaunakj_other/runs/nemo_rl_exports/qwen3_32b_online_dapo_draft3_bf16_megatron_anchor_20260317_081849_k2_clean"

export RESUME_RUN_ROOT="${RESUME_RUN_ROOT:-$DEFAULT_RESUME_RUN_ROOT}"
export CKPT_DIR="${CKPT_DIR:-$RESUME_RUN_ROOT/checkpoints}"

if [[ ! -d "$CKPT_DIR" ]]; then
  echo "ERROR: checkpoint directory not found at $CKPT_DIR" >&2
  echo "Set RESUME_RUN_ROOT or CKPT_DIR to a valid 32B checkpoint export before running the container repair." >&2
  exit 1
fi

export SOURCE_LAUNCHER="${SOURCE_LAUNCHER:-$REPO_ROOT/slurm_submits/resume_qwen3_32b_spec_decode_from_ckpt_non_colocated.sh}"
export TMP_SCRIPT="${TMP_SCRIPT:-/tmp/resume_qwen3_32b_spec_decode_from_ckpt_non_colocated_container.sh}"
export EXPORT_NAME_PREFIX="${EXPORT_NAME_PREFIX:-qwen3_32b_spec_decode_from_ckpt_non_colocated}"

exec bash "$REPO_ROOT/slurm_submits/fix_container_env_and_run_qwen3_8b_online_dapo_draft3_bf16.sh" "$@"
