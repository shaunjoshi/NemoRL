# Qwen3 32B Online DAPO Draft3 Megatron Handoff

## Context

This note captures the current 32B Megatron draft3 setup and the next changes to try in a fresh Codex session.

The new 32B files were created by copying the 14B Megatron-anchor setup and changing only the model and 32B-prefixed names and paths. The current baseline intentionally keeps the 14B runtime layout unchanged.

No local 32B Megatron run logs were found in this workspace. Local 32B runtime logs that do exist use DTensor, not `MegatronPolicyWorker`. That means the 32B Megatron setup below is not yet validated by prior local runs.

## Files

Configs:

- `examples/configs/qwen3-32b_online-dapo_draft3_no_spec_decode_bf16.yaml`
- `examples/configs/qwen3-32b_online-dapo_draft3_bf16.yaml`

Launchers:

- `slurm_submits/run_qwen3_32b_online_dapo_draft3_no_spec_decode_megatron_anchor.sh`
- `slurm_submits/run_qwen3_32b_online_dapo_draft3_bf16_megatron_anchor.sh`

Container wrappers:

- `slurm_submits/fix_container_env_and_run_qwen3_32b_online_dapo_draft3_no_spec_decode_megatron_anchor.sh`
- `slurm_submits/fix_container_env_and_run_qwen3_32b_online_dapo_draft3_bf16_megatron_anchor.sh`

## Current Baseline

This is the current baseline copied from 14B and left unchanged except for the model and naming:

- `policy.model_name=Qwen/Qwen3-32B`
- `policy.tokenizer.name=Qwen/Qwen3-32B`
- `cluster.num_nodes=1`
- `cluster.gpus_per_node=8`
- `MEGATRON_TP=4`
- `GEN_TP=2`
- `DRAFT_TP=2`
- `MAKE_SEQUENCE_LENGTH_DIVISIBLE_BY=4`
- `policy.megatron_cfg.tensor_model_parallel_size=4`
- `RUN_STEPS=1000000`
- `SAVE_PERIOD=20`
- `MAX_TOTAL_SEQUENCE_LENGTH=16384`
- `MAX_MODEL_LEN=16384`
- `GEN_MAX_NEW_TOKENS=14336`
- `NUM_PROMPTS_PER_STEP=4`
- `NUM_GENERATIONS_PER_PROMPT=16`
- `TRAIN_GLOBAL_BATCH_SIZE=32`
- `TRAIN_MICRO_BATCH_SIZE=1`
- `LOGPROB_BATCH_SIZE=1`
- `GENERATION_BATCH_SIZE=2`

## Commands

Smoke test no-spec first:

```bash
cd /home/scratch.shaunakj_other/Development/RL

RUN_STEPS=1 SAVE_PERIOD=1 \
bash slurm_submits/fix_container_env_and_run_qwen3_32b_online_dapo_draft3_no_spec_decode_megatron_anchor.sh
```

Smoke test spec:

```bash
cd /home/scratch.shaunakj_other/Development/RL

RUN_STEPS=1 SAVE_PERIOD=1 \
bash slurm_submits/fix_container_env_and_run_qwen3_32b_online_dapo_draft3_bf16_megatron_anchor.sh
```

Full no-spec:

```bash
cd /home/scratch.shaunakj_other/Development/RL

bash slurm_submits/fix_container_env_and_run_qwen3_32b_online_dapo_draft3_no_spec_decode_megatron_anchor.sh
```

Full spec:

```bash
cd /home/scratch.shaunakj_other/Development/RL

bash slurm_submits/fix_container_env_and_run_qwen3_32b_online_dapo_draft3_bf16_megatron_anchor.sh
```

## What To Try Next

Do not edit the baseline files first. Prefer env-var overrides so the baseline stays intact.

### 1. If the baseline works

- Keep it as the reference 32B Megatron copy.
- Only make a second tuned variant after the baseline has been validated.

### 2. If vLLM load or generation OOMs

Try this first:

```bash
cd /home/scratch.shaunakj_other/Development/RL

GEN_TP=4 GPU_MEMORY_UTILIZATION=0.60 \
RUN_STEPS=1 SAVE_PERIOD=1 \
bash slurm_submits/fix_container_env_and_run_qwen3_32b_online_dapo_draft3_no_spec_decode_megatron_anchor.sh
```

If that is still not enough, try:

```bash
cd /home/scratch.shaunakj_other/Development/RL

GEN_TP=4 GPU_MEMORY_UTILIZATION=0.60 \
MAX_MODEL_LEN=12288 MAX_TOTAL_SEQUENCE_LENGTH=12288 GEN_MAX_NEW_TOKENS=8192 \
RUN_STEPS=1 SAVE_PERIOD=1 \
bash slurm_submits/fix_container_env_and_run_qwen3_32b_online_dapo_draft3_no_spec_decode_megatron_anchor.sh
```

### 3. If Megatron model load or training OOMs

Try increasing Megatron tensor parallelism first:

```bash
cd /home/scratch.shaunakj_other/Development/RL

MEGATRON_TP=8 MAKE_SEQUENCE_LENGTH_DIVISIBLE_BY=8 \
RUN_STEPS=1 SAVE_PERIOD=1 \
bash slurm_submits/fix_container_env_and_run_qwen3_32b_online_dapo_draft3_no_spec_decode_megatron_anchor.sh
```

If generation is also tight, combine it with higher vLLM TP:

```bash
cd /home/scratch.shaunakj_other/Development/RL

MEGATRON_TP=8 MAKE_SEQUENCE_LENGTH_DIVISIBLE_BY=8 GEN_TP=4 \
RUN_STEPS=1 SAVE_PERIOD=1 \
bash slurm_submits/fix_container_env_and_run_qwen3_32b_online_dapo_draft3_no_spec_decode_megatron_anchor.sh
```

### 4. If it runs but memory headroom is poor

Reduce workload before changing more topology:

```bash
cd /home/scratch.shaunakj_other/Development/RL

NUM_PROMPTS_PER_STEP=2 NUM_GENERATIONS_PER_PROMPT=8 \
TRAIN_GLOBAL_BATCH_SIZE=16 GENERATION_BATCH_SIZE=1 \
RUN_STEPS=1 SAVE_PERIOD=1 \
bash slurm_submits/fix_container_env_and_run_qwen3_32b_online_dapo_draft3_no_spec_decode_megatron_anchor.sh
```

### 5. Suggested order of experiments

- Baseline no-spec smoke test
- Baseline spec smoke test
- No-spec with `GEN_TP=4`
- No-spec with `MEGATRON_TP=8`
- No-spec with `MEGATRON_TP=8 GEN_TP=4`
- Then adjust sequence lengths and batch sizes only if needed

## Guidance For A New Codex Session

Tell Codex to start from this file and keep two paths separate:

- baseline copied-from-14B files that should stay unchanged
- tuned 32B experiments that should be created as separate variants or via env-var overrides

The main thing to avoid is silently mutating the copied baseline before there is a passing 32B Megatron smoke run.
