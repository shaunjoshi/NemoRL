#!/usr/bin/env bash
set -eEuo pipefail
trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: ${BASH_COMMAND}" >&2; exit "$rc"' ERR

# Run this INSIDE the specdecode Docker container after starting it with
# `slurm_submits/start_specdecode_container.sh` or an equivalent docker command.
# It repairs the container Python environment to match the repo's expected
# runtime, then launches the Qwen2.5-Math 1.5B 4K spec-decode job and prints
# the log locations.

REPO_ROOT="/home/scratch.shaunakj_other/Development/RL"
SOURCE_LAUNCHER="${SOURCE_LAUNCHER:-$REPO_ROOT/slurm_submits/run_qwen2.5_math_1.5b_4k_spec_decode_seed123.sh}"
TMP_SCRIPT="${TMP_SCRIPT:-/tmp/run_qwen2.5_math_1.5b_4k_specdecode_container.sh}"
EXPORT_NAME_PREFIX="${EXPORT_NAME_PREFIX:-specdecode_qwen2.5_math_1.5b_4k_seed123}"
SITE_PACKAGES="/opt/nemo_rl_venv/lib/python3.12/site-packages"
# Use a host-mounted path so logs/checkpoints survive container exit and are
# immediately visible outside the container.
EXPORT_BASE="${EXPORT_BASE:-/home/scratch.shaunakj_other/runs/nemo_rl_exports}"

cd "$REPO_ROOT"

source /opt/nemo_rl_venv/bin/activate

# vLLM's CuMem allocator rejects expandable segments, so clear any inherited
# allocator overrides before we verify packages or launch workers.
unset PYTORCH_CUDA_ALLOC_CONF || true
unset PYTORCH_ALLOC_CONF || true

print_versions() {
  python - <<'PY'
from importlib.metadata import PackageNotFoundError, version

packages = [
    ("torch", "torch"),
    ("torchvision", "torchvision"),
    ("torchaudio", "torchaudio"),
    ("flash-attn", "flash_attn"),
    ("vllm", "vllm"),
    ("gguf", "gguf"),
    ("msgspec", "msgspec"),
    ("ray", "ray"),
    ("numpy", "numpy"),
    ("numba", "numba"),
    ("fsspec", "fsspec"),
]

for dist_name, label in packages:
    try:
        print(f"{label} = {version(dist_name)}")
    except PackageNotFoundError:
        print(f"{label} = <missing>")
PY
}

build_tools_ok() {
  python - <<'PY'
import importlib.util

required = ["pip", "setuptools", "wheel", "packaging", "ninja"]
missing = [name for name in required if importlib.util.find_spec(name) is None]
raise SystemExit(0 if not missing else 1)
PY
}

torch_stack_ok() {
  python - <<'PY'
from importlib.metadata import PackageNotFoundError, version


def get_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None

ok = True
ok = ok and get_version("torch") == "2.9.0+cu129"
ok = ok and get_version("torchvision") == "0.24.0+cu129"
ok = ok and get_version("torchaudio") == "2.9.0+cu129"

raise SystemExit(0 if ok else 1)
PY
}

ray_ok() {
  python - <<'PY'
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

try:
    ray = version("ray")
except PackageNotFoundError:
    raise SystemExit(1)

ok = ray == "2.49.2"

if ok:
    try:
        import ray as ray_module
    except Exception:
        ok = False

if ok:
    vendored_aiohttp = (
        Path(ray_module.__file__).resolve().parent
        / "_private"
        / "runtime_env"
        / "agent"
        / "thirdparty_files"
        / "aiohttp"
        / "__init__.py"
    )
    ok = vendored_aiohttp.exists()

raise SystemExit(0 if ok else 1)
PY
}

numpy_numba_ok() {
  python - <<'PY'
from importlib.metadata import PackageNotFoundError, version


def get_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def version_tuple(value):
    return tuple(int(part) for part in value.split(".")[:3])


numpy = get_version("numpy")
ok = numpy is not None and version_tuple(numpy) <= (2, 2, 999)

if ok:
    try:
        import numba  # noqa: F401
    except Exception:
        ok = False

raise SystemExit(0 if ok else 1)
PY
}

fsspec_ok() {
  python - <<'PY'
from importlib.metadata import PackageNotFoundError, version


def version_tuple(value):
    return tuple(int(part) for part in value.split(".")[:3])


try:
    fsspec = version("fsspec")
except PackageNotFoundError:
    raise SystemExit(1)

ok = (2023, 1, 0) <= version_tuple(fsspec) <= (2025, 10, 0)
raise SystemExit(0 if ok else 1)
PY
}

vllm_runtime_ok() {
  python - <<'PY'
from importlib.metadata import PackageNotFoundError, version
import importlib.util

try:
    vllm = version("vllm")
except PackageNotFoundError:
    raise SystemExit(1)

ok = vllm == "0.15.1"
ok = ok and importlib.util.find_spec("gguf") is not None
ok = ok and importlib.util.find_spec("msgspec") is not None

if ok:
    try:
        from vllm import SamplingParams
        SamplingParams(max_tokens=1)
    except Exception:
        ok = False

raise SystemExit(0 if ok else 1)
PY
}

cleanup_ray_install_temps() {
  rm -rf \
    "$SITE_PACKAGES"/~ay* \
    "$SITE_PACKAGES"/~orkflow
}

purge_ray_install() {
  cleanup_ray_install_temps
  rm -rf \
    "$SITE_PACKAGES"/ray \
    "$SITE_PACKAGES"/ray-*.dist-info
}

core_runtime_ok() {
  torch_stack_ok && ray_ok && numpy_numba_ok && fsspec_ok && vllm_runtime_ok
}

flash_attn_ok() {
  python - <<'PY'
from importlib.metadata import PackageNotFoundError, version

try:
    dist_version = version("flash-attn")
except PackageNotFoundError:
    raise SystemExit(1)

if dist_version != "2.8.1":
    raise SystemExit(1)

import flash_attn

if flash_attn.__version__ != "2.8.1":
    raise SystemExit(1)
PY
}

echo "[1/6] Cleaning up old Ray and vLLM processes"
ray stop --force || true
pkill -f EngineCore_DP0 || true
pkill -f VllmAsyncGenerationWorker || true
pkill -f stream_weights_via_ipc_zmq || true
sleep 5

cleanup_ray_install_temps

echo "[2/6] Inspecting installed versions"
print_versions

echo "[3/6] Repairing Python package versions if needed"
if ! build_tools_ok; then
  python -m pip install --no-cache-dir --upgrade \
    "pip" "setuptools" "wheel" "packaging" "ninja"
else
  echo "Build tools already match expectations"
fi

RUNTIME_REPAIRED=0
if core_runtime_ok && flash_attn_ok; then
  echo "Runtime packages already match expectations"
else
  if ! torch_stack_ok; then
    echo "Repairing torch/torchvision/torchaudio"
    python -m pip install --no-cache-dir --force-reinstall \
      "torch==2.9.0" "torchvision==0.24.0" "torchaudio==2.9.0" \
      --index-url https://download.pytorch.org/whl/cu129
    RUNTIME_REPAIRED=1
  else
    echo "Torch stack already matches expectations"
  fi

  if ! ray_ok; then
    echo "Repairing ray"
    purge_ray_install
    python -m pip install --no-cache-dir --force-reinstall \
      "ray[default]==2.49.2"
    RUNTIME_REPAIRED=1
  else
    echo "ray already matches expectations"
  fi

  if ! numpy_numba_ok; then
    echo "Repairing numpy/numba"
    python -m pip install --no-cache-dir --force-reinstall \
      "numpy<2.3" "numba"
    RUNTIME_REPAIRED=1
  else
    echo "numpy/numba already match expectations"
  fi

  if ! fsspec_ok; then
    echo "Repairing fsspec"
    python -m pip install --no-cache-dir --force-reinstall \
      "fsspec[http]<=2025.10.0,>=2023.1.0"
    RUNTIME_REPAIRED=1
  else
    echo "fsspec already matches expectations"
  fi

  if ! vllm_runtime_ok; then
    echo "Repairing vLLM and its dependencies"
    if ! ray_ok; then
      echo "Purging broken ray install before vLLM repair"
      purge_ray_install
    fi
    python -m pip install --no-cache-dir --force-reinstall \
      "vllm==0.15.1"
    RUNTIME_REPAIRED=1

    # vLLM can drift shared deps. Re-pin only what changed after its install.
    if ! torch_stack_ok; then
      echo "Re-pinning torch stack after vLLM install"
      python -m pip install --no-cache-dir --force-reinstall \
        "torch==2.9.0" "torchvision==0.24.0" "torchaudio==2.9.0" \
        --index-url https://download.pytorch.org/whl/cu129
    fi
    if ! ray_ok; then
      echo "Re-pinning ray after vLLM install"
      purge_ray_install
      python -m pip install --no-cache-dir --force-reinstall \
        "ray[default]==2.49.2"
    fi
    if ! numpy_numba_ok; then
      echo "Re-pinning numpy/numba after vLLM install"
      python -m pip install --no-cache-dir --force-reinstall \
        "numpy<2.3" "numba"
    fi
    if ! fsspec_ok; then
      echo "Re-pinning fsspec after vLLM install"
      python -m pip install --no-cache-dir --force-reinstall \
        "fsspec[http]<=2025.10.0,>=2023.1.0"
    fi
  else
    echo "vLLM runtime already matches expectations"
  fi
fi

if [[ "$RUNTIME_REPAIRED" == "1" ]] || ! flash_attn_ok; then
  python -m pip uninstall -y flash-attn flash_attn || true
  # flash-attn's published metadata can pull a newer torch build; keep the
  # already-pinned torch stack and rebuild flash-attn against it.
  python -m pip install --no-cache-dir --force-reinstall --no-build-isolation --no-deps \
    "flash-attn==2.8.1"
else
  echo "flash-attn already matches expectations"
fi

echo "[4/6] Verifying installed versions"
python - <<'PY'
from importlib.metadata import version

print("torch (dist) =", version("torch"))
print("torchvision (dist) =", version("torchvision"))
print("torchaudio (dist) =", version("torchaudio"))
print("flash_attn (dist) =", version("flash-attn"))
print("vllm (dist) =", version("vllm"))
print("gguf (dist) =", version("gguf"))
print("msgspec (dist) =", version("msgspec"))
print("ray (dist) =", version("ray"))
print("numpy (dist) =", version("numpy"))
print("numba (dist) =", version("numba"))
print("fsspec (dist) =", version("fsspec"))

import flash_attn
import gguf
import msgspec
import numba
import numpy
import ray
import torch
import torchaudio
import torchvision
import vllm
from vllm import SamplingParams

print("torch =", torch.__version__)
print("torchvision =", torchvision.__version__)
print("torchaudio =", torchaudio.__version__)
print("flash_attn =", flash_attn.__version__)
print("vllm =", vllm.__version__)
print("gguf =", getattr(gguf, "__version__", "<unknown>"))
print("msgspec =", msgspec.__version__)
print("ray =", ray.__version__)
print("numpy =", numpy.__version__)
print("numba =", numba.__version__)
print("fsspec =", version("fsspec"))

SamplingParams(max_tokens=1)

assert torch.__version__ == "2.9.0+cu129", torch.__version__
assert torchvision.__version__ == "0.24.0+cu129", torchvision.__version__
assert torchaudio.__version__ == "2.9.0+cu129", torchaudio.__version__
assert flash_attn.__version__ == "2.8.1", flash_attn.__version__
assert vllm.__version__ == "0.15.1", vllm.__version__
assert ray.__version__ == "2.49.2", ray.__version__
assert tuple(int(x) for x in numpy.__version__.split(".")[:2]) <= (2, 2), numpy.__version__
PY

# Reduce Ray's tendency to kill workers under transient high host-memory usage.
export RAY_memory_usage_threshold=0.98

echo "[5/6] Generating container-safe launcher"
sed \
  -e 's#^source "\$REPO_ROOT/.venv/bin/activate"#source /opt/nemo_rl_venv/bin/activate#' \
  -e 's#^ray stop --force || true#/opt/nemo_rl_venv/bin/ray stop --force || true#' \
  -e 's#^export POLICY_PY_REAL=.*#export POLICY_PY_REAL="/opt/nemo_rl_venv/bin/python"#' \
  "$SOURCE_LAUNCHER" > "$TMP_SCRIPT"
chmod +x "$TMP_SCRIPT"

EXPORT_ROOT="$EXPORT_BASE/${EXPORT_NAME_PREFIX}_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$EXPORT_ROOT"

echo "[6/6] Starting job"
nohup bash "$TMP_SCRIPT" \
  "++logger.log_dir=$EXPORT_ROOT/logs" \
  "++checkpointing.checkpoint_dir=$EXPORT_ROOT/checkpoints" \
  > "$EXPORT_ROOT/launcher.stdout.log" 2> "$EXPORT_ROOT/launcher.stderr.log" &

LAUNCHER_PID=$!
echo "$LAUNCHER_PID" | tee "$EXPORT_ROOT/pid"

# Surface immediate startup failures instead of only returning a dead pid.
sleep 5
if ! kill -0 "$LAUNCHER_PID" 2>/dev/null; then
  echo "Launcher exited during startup. Export root: $EXPORT_ROOT" >&2
  if [[ -s "$EXPORT_ROOT/launcher.stderr.log" ]]; then
    echo "--- launcher.stderr.log ---" >&2
    sed -n '1,160p' "$EXPORT_ROOT/launcher.stderr.log" >&2
  fi
  if [[ -s "$EXPORT_ROOT/launcher.stdout.log" ]]; then
    echo "--- launcher.stdout.log ---" >&2
    sed -n '1,160p' "$EXPORT_ROOT/launcher.stdout.log" >&2
  fi
  exit 1
fi

if [[ "${COPY_LAUNCHER_LOGS_EVERY_15M:-0}" == "1" ]]; then
  LOG_COPY_SCRIPT="${LOG_COPY_SCRIPT:-$REPO_ROOT/slurm_submits/copy_container_log_every_15m.sh}"
  LOG_COPY_DEST_ROOT="${LOG_COPY_DEST_ROOT:-$REPO_ROOT/runs/container_log_copies}"
  mkdir -p "$LOG_COPY_DEST_ROOT" || true
  chmod 1777 "$LOG_COPY_DEST_ROOT" || true
  INTERVAL_SECONDS="${INTERVAL_SECONDS:-900}" \
    DEST_ROOT="$LOG_COPY_DEST_ROOT" \
    nohup bash "$LOG_COPY_SCRIPT" "$EXPORT_ROOT/launcher.stdout.log" \
      > "$EXPORT_ROOT/log_copy.stdout.log" 2> "$EXPORT_ROOT/log_copy.stderr.log" &
  echo $! | tee "$EXPORT_ROOT/log_copy.pid"
  echo "Log copy loop: $EXPORT_ROOT/log_copy.stdout.log"
fi

echo "Export root: $EXPORT_ROOT"
echo "Tail stdout: tail -f $EXPORT_ROOT/launcher.stdout.log"
echo "Tail stderr: tail -f $EXPORT_ROOT/launcher.stderr.log"
