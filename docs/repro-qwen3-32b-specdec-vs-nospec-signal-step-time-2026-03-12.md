# Qwen3-32B Signal Run Step-Time Analysis

Date: 2026-03-12

This note summarizes why the Qwen3-32B GRPO signal runs are slow per step, and
why speculative decoding does not materially improve end-to-end step time in
this setup.

## Compared Runs

- Specdecode launcher: `slurm_submits/run_qwen3_32b_spec_decode_signal_seed123.sh`
- No-spec launcher: `slurm_submits/run_qwen3_32b_no_spec_decode_signal_seed123.sh`
- Specdecode base config: `examples/configs/recipes/llm/grpo-qwen3-32b-spec-decode-8n4g.yaml`
- No-spec base config: `examples/configs/recipes/llm/grpo-qwen3-32b-no-spec-decode-8n4g.yaml`

The two signal launchers are intended to be behaviorally identical except for:

- speculative decoding being enabled vs disabled
- output naming (`checkpoint_dir`, `log_dir`, export prefix)

## Timing Snapshot

### No speculative decoding

```text
Total step time: 988.62s
policy_training: 700.79s (70.9%)
policy_and_reference_logprobs: 244.23s (24.7%)
generation: 28.02s (2.8%)
prepare_for_generation/total: 14.78s (1.5%)
prepare_for_generation/transfer_and_update_weights: 6.11s (0.6%)
```

### With speculative decoding

```text
Training Results:
Loss: -0.0375
Generation KL Error: 0.0018
Avg Reward: 0.4648
Mean Generation Length: 2027.6562
Token Acceptance Rate: 0.6455 (340730/527826)

Timing:
Total step time: 985.32s
policy_training: 672.11s (68.2%)
policy_and_reference_logprobs: 251.53s (25.5%)
generation: 45.41s (4.6%)
prepare_for_generation/total: 15.46s (1.6%)
prepare_for_generation/transfer_and_update_weights: 6.24s (0.6%)
```

## Main Observation

Specdecode does not provide a meaningful end-to-end speedup in this experiment.

- Total step time changes from `988.62s` to `985.32s`
- Net improvement is only `3.30s`, or about `0.3%`

Generation is actually slower with speculative decoding in this setup:

- No-spec generation: `28.02s`
- Specdecode generation: `45.41s`
- Delta: specdecode is `17.39s` slower

This is true despite a healthy acceptance rate of `0.6455`.

## Why Each Step Takes So Long

The step time is dominated by training and logprob computation, not by decoding.

### 1. Each GRPO step processes a large rollout batch

The 32B signal launcher sets:

- `grpo.num_prompts_per_step=16`
- `grpo.num_generations_per_prompt=16`
- effective samples per step: `16 * 16 = 256`

See `slurm_submits/run_qwen3_32b_no_spec_decode_signal_seed123.sh` and
`slurm_submits/run_qwen3_32b_spec_decode_signal_seed123.sh`.

### 2. Sequences are long

The signal launcher also sets:

- `policy.max_total_sequence_length=3072`
- `policy.generation.max_new_tokens=2048`
- `data.max_input_seq_length=1024`

In the specdecode run, the mean generation length is about `2028` tokens, which
is already close to the `2048` generation cap. That means the model is
regularly handling very long response sequences.

### 3. GRPO does more than generation

One GRPO step includes:

1. Generation
2. Current-policy logprob computation
3. Reference-policy logprob computation
4. Policy training

The algorithm structure is visible in `nemo_rl/algorithms/grpo.py`, where each
step times:

- `policy_and_reference_logprobs`
- `policy_training`

This matches the timing breakdown observed in the run logs.

### 4. Reference-policy KL is enabled

The inherited base config `examples/configs/grpo_math_1B.yaml` sets:

- `loss_fn.reference_policy_kl_penalty: 0.01`

That means the step includes the reference-policy logprob pass unless explicitly
disabled. This adds substantial cost.

### 5. Memory-saving settings trade speed for fit

The 32B signal launcher uses:

- `policy.train_micro_batch_size=1`
- `policy.logprob_batch_size=1`
- `policy.dtensor_cfg.cpu_offload=true`
- `policy.dtensor_cfg.activation_checkpointing=true`

These are reasonable settings for fitting a 32B model on 8 GPUs, but they are
not speed-optimized:

- microbatch size `1` means many tiny microbatches
- CPU offload reduces memory pressure but adds transfer overhead
- activation checkpointing saves memory but increases recomputation during train

## Is ~985-990s Per Step Expected?

Yes, for this exact setup, it is broadly expected.

There is no obvious hidden multiplier like extra GRPO epochs:

- `grpo.max_num_epochs: 1` in `examples/configs/grpo_math_1B.yaml`

The slow step time is mainly explained by:

- a 32B model
- `256` rollouts per step
- long outputs
- reference-policy logprob computation
- training microbatch size `1`
- CPU offload
- activation checkpointing

## Why Specdecode Barely Moves Total Step Time

Specdecode only affects the generation part of the step, but generation is a
small slice of total time in this experiment:

- no-spec generation share: `2.8%`
- specdecode generation share: `4.6%`

The step is dominated by:

- `policy_training`
- `policy_and_reference_logprobs`

Together they account for roughly `95%` of total step time. Even a large decode
speedup would not dramatically reduce wall-clock step time unless training and
logprob costs are also reduced.

## Practical Conclusion

For this 32B signal setup:

- the long step time is expected
- the main bottleneck is policy training, followed by policy/reference logprobs
- speculative decoding is not a meaningful wall-clock win here
- the current experiment is better interpreted as a training-cost-dominated GRPO
  setup, not a decode-dominated one

## Biggest Levers If Faster Steps Are Needed

The most direct ways to reduce step time are:

- lower `grpo.num_generations_per_prompt`
- lower `grpo.num_prompts_per_step`
- lower `policy.generation.max_new_tokens`
- lower `policy.max_total_sequence_length`
- raise `policy.train_micro_batch_size` or `policy.logprob_batch_size` if memory allows
- disable reference-policy logprobs only if changing loss behavior is acceptable
- reduce or remove CPU offload / activation checkpointing only if the model still fits

For fair specdecode vs no-specdecode comparisons, keep all non-specdecode
settings identical and change only the speculative decoding configuration.

## Ranked Levers

Below are two rankings:

- expected wall-clock speedup
- how well the change preserves the meaning of the current experiment

### Ranking By Likely Step-Time Reduction

This ranking is for "what is most likely to make steps faster" on this exact
32B GRPO signal setup.

1. Lower total rollouts per step by reducing `grpo.num_generations_per_prompt`
   and/or `grpo.num_prompts_per_step`
2. Lower `policy.generation.max_new_tokens`
3. Lower `policy.max_total_sequence_length`
4. Disable reference-policy logprob computation only if changing the GRPO loss
   is acceptable
5. Increase `policy.train_micro_batch_size` if memory allows
6. Increase `policy.logprob_batch_size` if memory allows
7. Reduce or remove `policy.dtensor_cfg.cpu_offload` if the run still fits
8. Reduce or remove `policy.dtensor_cfg.activation_checkpointing` if the run
   still fits

Why this ordering:

- Reducing rollouts per step cuts the amount of generation, logprob work, and
  policy training almost directly.
- Reducing output length or total sequence length cuts token-level work across
  the expensive parts of the step.
- Skipping reference-policy logprobs removes a substantial pass, but it changes
  the training objective and is therefore not a like-for-like GRPO comparison.
- Increasing microbatch sizes or reducing offload/checkpointing can help a lot,
  but only if the model has enough memory headroom.

### Ranking By Preserving Experiment Fidelity

This ranking is for "what should be tried first if the goal is to keep the
specdecode vs no-specdecode comparison as fair as possible."

1. Increase `policy.logprob_batch_size` if memory allows
2. Increase `policy.train_micro_batch_size` if memory allows
3. Reduce or remove `policy.dtensor_cfg.cpu_offload` if the run still fits
4. Reduce or remove `policy.dtensor_cfg.activation_checkpointing` if the run
   still fits
5. Lower `grpo.num_generations_per_prompt`
6. Lower `grpo.num_prompts_per_step`
7. Lower `policy.generation.max_new_tokens`
8. Lower `policy.max_total_sequence_length`
9. Disable reference-policy logprobs only if a different loss/objective is
   acceptable

Why this ordering:

- Changing microbatch size or memory-management settings can improve throughput
  without intentionally changing the data distribution or loss function.
- Reducing prompts/generations per step changes the effective amount of data and
  the per-step optimization signal.
- Reducing generation length or total sequence length changes the task and often
  changes rewards, KL, and exploration behavior.
- Disabling reference-policy logprobs changes the learning objective, so it is
  the least faithful option.

### Practical Recommendation For This Exact Comparison

If the goal is a cleaner specdecode vs no-specdecode wall-clock comparison
without changing the experiment too much, the best order to try is:

1. try a larger `policy.logprob_batch_size`
2. try a larger `policy.train_micro_batch_size`
3. if memory allows, reduce CPU offload
4. if memory allows, reduce activation checkpointing

If the goal is simply to get faster iterations as quickly as possible, the most
powerful lever is reducing total samples per step:

- first reduce `grpo.num_generations_per_prompt`
- then reduce `grpo.num_prompts_per_step`

For a fair specdecode vs no-specdecode comparison, any chosen change should be
applied symmetrically to both launchers.
