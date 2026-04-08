#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/home/scratch.shaunakj_other/Development/RL"
OVERLAY_ROOT="${VLLM_TURBOQUANT_OVERLAY_ROOT:-$REPO_ROOT/slurm_submits/vllm_pr38280_overlay}"

export PYTHONPATH="$OVERLAY_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_KV_CACHE_DTYPE="${VLLM_KV_CACHE_DTYPE:-turboquant}"
export VLLM_TURBOQUANT_USE_TRITON="${VLLM_TURBOQUANT_USE_TRITON:-1}"
export NRL_VLLM_ASYNC_TIMEOUT_SECONDS="${NRL_VLLM_ASYNC_TIMEOUT_SECONDS:-1800}"
export RUN_STEPS="${RUN_STEPS:-1000000}"

if [[ -n "${HF_TOKEN:-}" && -z "${HUGGINGFACE_HUB_TOKEN:-}" ]]; then
  export HUGGINGFACE_HUB_TOKEN="$HF_TOKEN"
elif [[ -n "${HUGGINGFACE_HUB_TOKEN:-}" && -z "${HF_TOKEN:-}" ]]; then
  export HF_TOKEN="$HUGGINGFACE_HUB_TOKEN"
fi

if [[ -n "${TRAIN_MICRO_BATCH_SIZE:-}" && -z "${LOGPROB_BATCH_SIZE:-}" ]]; then
  export LOGPROB_BATCH_SIZE="$TRAIN_MICRO_BATCH_SIZE"
elif [[ -n "${LOGPROB_BATCH_SIZE:-}" && -z "${TRAIN_MICRO_BATCH_SIZE:-}" ]]; then
  export TRAIN_MICRO_BATCH_SIZE="$LOGPROB_BATCH_SIZE"
fi

exec bash "$REPO_ROOT/slurm_submits/run_qwen3_32b_online_dapo_draft3_bf16_megatron_anchor_k3_no_val_no_ckpt.sh" "$@"
