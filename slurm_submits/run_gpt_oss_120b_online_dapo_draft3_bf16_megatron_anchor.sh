#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/home/scratch.shaunakj_other/Development/RL"
RUNS_ROOT="/home/scratch.shaunakj_other/runs"

# GPT-OSS 120B verifier + local 1B speculative draft wrapper around the
# proven Megatron anchor launcher.
export CONFIG="${CONFIG:-examples/configs/gpt-oss-120b_online-dapo_draft3_no_spec_decode_bf16.yaml}"
export SPEC_DRAFT_MODEL="${SPEC_DRAFT_MODEL:-/home/scratch.shaunakj_other/runs/models/gpt-oss-120b-1B-draft-improved/}"
export HF_HOME="${HF_HOME:-$RUNS_ROOT/hf_cache}"
export NRL_MEGATRON_CHECKPOINT_DIR="${NRL_MEGATRON_CHECKPOINT_DIR:-$RUNS_ROOT/models/nemo_rl_megatron_cache}"
export MEGATRON_TP="${MEGATRON_TP:-1}"
export GEN_TP="${GEN_TP:-8}"
export DRAFT_TP="${DRAFT_TP:-$GEN_TP}"
export GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.50}"
export NRL_VLLM_SLEEP_LEVEL="${NRL_VLLM_SLEEP_LEVEL:-2}"
export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND-}"
export VLLM_DISABLE_HYBRID_KV_CACHE_MANAGER="${VLLM_DISABLE_HYBRID_KV_CACHE_MANAGER:-true}"
export VENV_NAMESPACE="${VENV_NAMESPACE:-gpt-oss-120b-online-dapo-draft3-spec-anchored-${SLURM_JOB_ID:-manual}}"
export MEGATRON_USE_DISTRIBUTED_OPTIMIZER="${MEGATRON_USE_DISTRIBUTED_OPTIMIZER:-false}"
export MEGATRON_OVERLAP_PARAM_GATHER="${MEGATRON_OVERLAP_PARAM_GATHER:-false}"
export MEGATRON_DP_SHARDING_STRATEGY="${MEGATRON_DP_SHARDING_STRATEGY:-no_shard}"
export MEGATRON_EXPERT_PARALLEL_SIZE="${MEGATRON_EXPERT_PARALLEL_SIZE:-8}"
export MEGATRON_SEQUENCE_PARALLEL="${MEGATRON_SEQUENCE_PARALLEL:-false}"

mkdir -p "$HF_HOME" "$NRL_MEGATRON_CHECKPOINT_DIR"

exec bash "$REPO_ROOT/slurm_submits/run_qwen3_32b_online_dapo_draft3_bf16_megatron_anchor.sh" \
  "++policy.megatron_cfg.expert_model_parallel_size=${MEGATRON_EXPERT_PARALLEL_SIZE}" \
  "++policy.megatron_cfg.sequence_parallel=${MEGATRON_SEQUENCE_PARALLEL}" \
  "++policy.megatron_cfg.optimizer.use_distributed_optimizer=${MEGATRON_USE_DISTRIBUTED_OPTIMIZER}" \
  "++policy.megatron_cfg.distributed_data_parallel_config.overlap_param_gather=${MEGATRON_OVERLAP_PARAM_GATHER}" \
  "++policy.megatron_cfg.distributed_data_parallel_config.data_parallel_sharding_strategy=${MEGATRON_DP_SHARDING_STRATEGY}" \
  "$@"
