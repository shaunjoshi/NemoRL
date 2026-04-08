#!/usr/bin/env bash
set -euo pipefail

# Run one seed directly inside an existing interactive Slurm allocation.
REPO_ROOT="/home/scratch.shaunakj_other/Development/RL"
RUN_DIR="/home/scratch.shaunakj_other/Development/RL/slurm_submits/generated-20260304-185657"

source "$REPO_ROOT/.venv/bin/activate"
cd "$RUN_DIR"

# Pin runtime behavior for this session.
export NEMO_RL_PY_EXECUTABLES_SYSTEM=1
export NRL_FORCE_REBUILD_VENVS=false
export RAY_ENABLE_UV_RUN_RUNTIME_ENV=0

# Pin training/checkpoint settings.
export RUN_STEPS=135
export SAVE_PERIOD=50
export CONCURRENT_TRAIN_JOBS=1
export GENERATIONS_PER_PROMPT=16

exec bash submit_eagle_tardrift_seed123.sbatch train
