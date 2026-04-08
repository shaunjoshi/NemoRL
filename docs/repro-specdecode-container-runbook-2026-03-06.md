# SpecDecode Container Runbook

This note explains how to restart the spec-decode workflow on a fresh machine/session using the saved helper scripts in `slurm_submits`.

## Goal

Start the `nemo-rl:specdecode-vllm015` Docker container, repair the container Python environment so it matches the current repo requirements, and launch the spec-decode GRPO job with logs written to a container-local export directory.

## Current Helper Scripts

Host-side entrypoint:

- `slurm_submits/start_specdecode_container.sh`

In-container env repair + launch:

- `slurm_submits/fix_container_env_and_run_specdecode_8k.sh`

## What The Saved Scripts Do

`slurm_submits/start_specdecode_container.sh`:

- Loads `/home/scratch.shaunakj_other/Development/nemo-rl-specdecode-vllm015.tar` if the image is not already present.
- Creates or reuses the container `nemo-rl-specdecode-src`.
- Mounts `/home/scratch.shaunakj_other/Development/RL` into the same path inside the container.
- Opens an interactive shell inside the container.

`slurm_submits/fix_container_env_and_run_specdecode_8k.sh`:

- Activates `/opt/nemo_rl_venv`.
- Reinstalls the versions this repo currently expects:
  - `torch==2.9.0`
  - `torchvision==0.24.0`
  - `torchaudio==2.9.0`
  - `flash-attn==2.8.1`
  - `vllm==0.15.1`
  - `ray[default]==2.49.2`
  - `numpy<2.3`
  - `numba`
- Verifies those versions.
- Cleans up stale Ray and vLLM processes.
- Rewrites `POLICY_PY` to `/opt/nemo_rl_venv/bin/python` in a temporary launcher copy.
- Starts the GRPO 8K spec-decode run using
  `examples/configs/recipes/llm/grpo-deepscaler-1.5b-8K-spec-decode.yaml`.

## Start The Container

Run this on the host:

```bash
bash /home/scratch.shaunakj_other/Development/RL/slurm_submits/start_specdecode_container.sh
```

This should leave you inside the container shell.

## Repair The Container Env And Start The Job

Run this inside the container:

```bash
bash /home/scratch.shaunakj_other/Development/RL/slurm_submits/fix_container_env_and_run_specdecode_8k.sh
```

The script prints:

- the launched background PID
- the `EXPORT_ROOT`
- the tail commands for stdout and stderr

The log and checkpoint outputs are written under:

```bash
/tmp/nemo_rl_exports/specdecode_seed123_8k_<timestamp>/
```

## Tail The Latest Logs

Inside the container:

```bash
LATEST=$(ls -dt /tmp/nemo_rl_exports/specdecode_seed123_8k_* | head -n 1)
echo "$LATEST"
tail -f "$LATEST/launcher.stdout.log" "$LATEST/launcher.stderr.log"
```

If you only want stderr:

```bash
LATEST=$(ls -dt /tmp/nemo_rl_exports/specdecode_seed123_8k_* | head -n 1)
tail -f "$LATEST/launcher.stderr.log"
```

## Check The Running PID

Inside the container:

```bash
LATEST=$(ls -dt /tmp/nemo_rl_exports/specdecode_seed123_8k_* | head -n 1)
cat "$LATEST/pid"
ps -fp "$(cat "$LATEST/pid")"
```

## Export Logs Back To The Host

On the host:

```bash
LATEST_DIR=$(docker exec nemo-rl-specdecode-src /bin/bash -lc 'ls -dt /tmp/nemo_rl_exports/specdecode_seed123_8k_* | head -n 1')
docker cp "nemo-rl-specdecode-src:$LATEST_DIR" /home/scratch.shaunakj_other/Development/
```

## Common Failure Modes

Wrong Python path inside Ray workers:

- Symptom: `.../Development/RL/.venv/bin/python: No such file or directory`
- Fix: use the saved fix script, which rewrites `POLICY_PY` to `/opt/nemo_rl_venv/bin/python`

PyTorch version mismatch:

- Symptom: `AssertionError: This patch is needed for torch 2.9.0`
- Fix: use the saved fix script, which reinstalls `torch==2.9.0`

FlashAttention ABI mismatch:

- Symptom: `flash_attn_2_cuda ... undefined symbol`
- Fix: reinstall `flash-attn==2.8.1` after pinning torch to `2.9.0`

Numba / NumPy mismatch:

- Symptom: `Numba needs NumPy 2.2 or less. Got NumPy 2.3`
- Fix: use the saved fix script, which reinstalls `numpy<2.3` and `numba`

Ray host-memory OOM:

- Symptom: Ray kills workers under memory pressure
- Current mitigation in the saved launch script:
  - `RAY_memory_usage_threshold=0.98`
  - lower generation and GRPO workload settings

## Minimal Recovery Flow

If the instance restarts and you need the shortest path:

1. On the host:

```bash
bash /home/scratch.shaunakj_other/Development/RL/slurm_submits/start_specdecode_container.sh
```

2. Inside the container:

```bash
bash /home/scratch.shaunakj_other/Development/RL/slurm_submits/fix_container_env_and_run_specdecode_8k.sh
```

3. Inside the container:

```bash
LATEST=$(ls -dt /tmp/nemo_rl_exports/specdecode_seed123_8k_* | head -n 1)
tail -f "$LATEST/launcher.stdout.log" "$LATEST/launcher.stderr.log"
```
