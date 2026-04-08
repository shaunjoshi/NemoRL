#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/home/scratch.shaunakj_other/Development/RL"
SCR="/home/scratch.shaunakj_other"

# 1n8g Qwen3-32B GRPO recipe with a smaller but still useful batch.
# This keeps the target model fixed at 32B so spec-decode behavior is measured
# on the same model family, while reducing per-step cost enough to iterate.
CONFIG="examples/configs/recipes/llm/grpo-qwen3-32b-spec-decode-8n4g.yaml"
RUN_STEPS="${RUN_STEPS:-30}"
SAVE_PERIOD="${SAVE_PERIOD:-15}"

source "$REPO_ROOT/.venv/bin/activate"
cd "$REPO_ROOT"

# Clean up state from prior failed interactive runs.
ray stop --force || true
pkill -f "EngineCore_DP0" || true
pkill -f "VllmAsyncGenerationWorker" || true
sleep 5

# Pin runtime behavior (match interactive_submit pattern).
export NEMO_RL_PY_EXECUTABLES_SYSTEM=1
export NRL_FORCE_REBUILD_VENVS=false
export RAY_ENABLE_UV_RUN_RUNTIME_ENV=0
export POLICY_PY="$REPO_ROOT/.venv/bin/python"

# Temp / cache dirs on scratch.
export TMPDIR="$SCR/t"
export TMP="$SCR/t"
export TEMP="$SCR/t"
export UV_CACHE_DIR="$SCR/.cache/uv"
export XDG_CACHE_HOME="$SCR/.cache"
export VLLM_CACHE_ROOT="$SCR/.cache/vllm"
export HF_HOME="$SCR/.cache/hf_user"
export HF_HUB_CACHE="$SCR/.cache/hf_user/hub"
export HUGGINGFACE_HUB_CACHE="$SCR/.cache/hf_user/hub"
export HF_DATASETS_CACHE="$SCR/.cache/hf_json_cache"

# Ray / vLLM / misc.
export RAY_TMPDIR="$SCR/t/ray"
export PYTHONUNBUFFERED=1
export NRL_FORCE_LOCAL_RAY=true
export VLLM_DISABLE_COMPILE_CACHE=1

mkdir -p "$SCR/t" "$SCR/logs" "$SCR/results" "$SCR/t/ray"

CONFIG_OVERRIDES=(
  "++grpo.seed=123"
  "++grpo.max_num_steps=${RUN_STEPS}"
  "++grpo.num_prompts_per_step=16"
  "++grpo.num_generations_per_prompt=16"
  "++checkpointing.save_period=${SAVE_PERIOD}"
  "++checkpointing.checkpoint_dir=results/grpo-qwen3-32b-specdecode-signal-1n8g"
  "++policy.model_name=Qwen/Qwen3-32B"
  "++policy.tokenizer.name=Qwen/Qwen3-32B"
  "++policy.train_global_batch_size=256"
  "++policy.train_micro_batch_size=1"
  "++policy.logprob_batch_size=1"
  "++policy.max_total_sequence_length=3072"
  "++policy.dtensor_cfg._v2=false"
  "++policy.dtensor_cfg.enabled=true"
  "++policy.dtensor_cfg.cpu_offload=true"
  "++policy.dtensor_cfg.activation_checkpointing=true"
  "++policy.dtensor_cfg.tensor_parallel_size=1"
  "++policy.dynamic_batching.enabled=true"
  "++policy.sequence_packing.enabled=false"
  "++policy.make_sequence_length_divisible_by=1"
  "++policy.megatron_cfg.enabled=false"
  "++policy.generation.max_new_tokens=2048"
  "++policy.generation.temperature=0.6"
  "++policy.generation.vllm_cfg.tensor_parallel_size=2"
  "++policy.generation.vllm_cfg.gpu_memory_utilization=0.70"
  "++policy.generation.vllm_cfg.max_model_len=3072"
  "++policy.generation.vllm_cfg.async_engine=true"
  "++policy.generation.vllm_cfg.load_format=auto"
  "++policy.generation.vllm_cfg.enable_vllm_metrics_logger=true"
  "++policy.generation.vllm_cfg.vllm_metrics_logger_interval=0.5"
  "++policy.generation.vllm_kwargs.speculative_config.method=draft_model"
  "++policy.generation.vllm_kwargs.speculative_config.model=Qwen/Qwen3-0.6B"
  "++policy.generation.vllm_kwargs.speculative_config.num_speculative_tokens=3"
  "++policy.generation.vllm_kwargs.speculative_config.draft_tensor_parallel_size=2"
  "++data.max_input_seq_length=1024"
  "++logger.log_dir=logs/grpo-qwen3-32b-specdecode-signal-1n8g"
  "++logger.wandb_enabled=false"
  "++logger.tensorboard_enabled=true"
  "++cluster.gpus_per_node=8"
  "++cluster.num_nodes=1"
)

exec python - \
  --config "$CONFIG" \
  "${CONFIG_OVERRIDES[@]}" \
  "$@" \
  <<'PY'
import os
import runpy
import sys

from nemo_rl.distributed.ray_actor_environment_registry import ACTOR_ENVIRONMENT_REGISTRY

policy_py = os.environ["POLICY_PY"]
ACTOR_ENVIRONMENT_REGISTRY[
    "nemo_rl.models.policy.workers.dtensor_policy_worker_v2.DTensorPolicyWorkerV2"
] = policy_py
ACTOR_ENVIRONMENT_REGISTRY[
    "nemo_rl.models.policy.workers.dtensor_policy_worker.DTensorPolicyWorker"
] = policy_py

sys.argv = ["examples/run_grpo.py", *sys.argv[1:]]
runpy.run_path("examples/run_grpo.py", run_name="__main__")
PY
