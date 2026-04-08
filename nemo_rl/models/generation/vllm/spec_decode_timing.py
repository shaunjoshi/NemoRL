import functools
import threading
import time
from typing import Any

import torch


_SPEC_DECODE_TIMING_PATCH_LOCK = threading.Lock()
_SPEC_DECODE_TIMING_PATCHED = False
_SPEC_DECODE_TIMING_STATE_LOCK = threading.Lock()
_SPEC_DECODE_TIMING_ENABLED = False
_SPEC_DECODE_CUDA_EVENTS: dict[str, list[tuple[int | None, Any, Any]]] = {
    "verifier": [],
    "draft": [],
}
_SPEC_DECODE_CPU_TOTALS = {"verifier": 0.0, "draft": 0.0}


def _uses_model_based_spec_decode(spec_config: Any) -> bool:
    if spec_config is None:
        return False

    uses_draft_model = getattr(spec_config, "uses_draft_model", None)
    if callable(uses_draft_model):
        try:
            if uses_draft_model():
                return True
        except Exception:
            pass

    use_eagle = getattr(spec_config, "use_eagle", None)
    if callable(use_eagle):
        try:
            if use_eagle():
                return True
        except Exception:
            pass

    return False


def _record_spec_decode_cpu_timing(bucket: str, elapsed_s: float) -> None:
    with _SPEC_DECODE_TIMING_STATE_LOCK:
        _SPEC_DECODE_CPU_TOTALS[bucket] += max(float(elapsed_s), 0.0)


def _record_spec_decode_cuda_timing(
    bucket: str,
    device_index: int | None,
    start_event: Any,
    end_event: Any,
) -> None:
    with _SPEC_DECODE_TIMING_STATE_LOCK:
        _SPEC_DECODE_CUDA_EVENTS[bucket].append((device_index, start_event, end_event))


def clear_spec_decode_step_timing_metrics() -> None:
    with _SPEC_DECODE_TIMING_STATE_LOCK:
        for values in _SPEC_DECODE_CUDA_EVENTS.values():
            values.clear()
        for key in _SPEC_DECODE_CPU_TOTALS:
            _SPEC_DECODE_CPU_TOTALS[key] = 0.0


def enable_spec_decode_step_timing_metrics() -> None:
    global _SPEC_DECODE_TIMING_ENABLED
    with _SPEC_DECODE_TIMING_STATE_LOCK:
        _SPEC_DECODE_TIMING_ENABLED = True


def disable_spec_decode_step_timing_metrics() -> None:
    global _SPEC_DECODE_TIMING_ENABLED
    with _SPEC_DECODE_TIMING_STATE_LOCK:
        _SPEC_DECODE_TIMING_ENABLED = False


def _is_spec_decode_step_timing_enabled() -> bool:
    with _SPEC_DECODE_TIMING_STATE_LOCK:
        return _SPEC_DECODE_TIMING_ENABLED


def _snapshot_spec_decode_timing_bucket(bucket: str) -> float:
    with _SPEC_DECODE_TIMING_STATE_LOCK:
        events = list(_SPEC_DECODE_CUDA_EVENTS[bucket])
        cpu_total = float(_SPEC_DECODE_CPU_TOTALS[bucket])

    if not events:
        return cpu_total

    synchronized_devices = set()
    for device_index, _, _ in events:
        if device_index in synchronized_devices:
            continue
        torch.cuda.synchronize(device_index)
        synchronized_devices.add(device_index)

    total = cpu_total
    for _, start_event, end_event in events:
        total += start_event.elapsed_time(end_event) / 1000.0
    return total


def get_spec_decode_step_timing_metrics() -> dict[str, float]:
    return {
        "spec_decode_verifier_time_seconds": _snapshot_spec_decode_timing_bucket(
            "verifier"
        ),
        "spec_decode_draft_time_seconds": _snapshot_spec_decode_timing_bucket("draft"),
    }


def _time_spec_decode_method(bucket: str):
    def decorator(fn):
        @functools.wraps(fn)
        def wrapped(self, *args, **kwargs):
            if not _is_spec_decode_step_timing_enabled():
                return fn(self, *args, **kwargs)

            spec_config = getattr(self, "speculative_config", None)
            if not _uses_model_based_spec_decode(spec_config):
                return fn(self, *args, **kwargs)

            device = getattr(self, "device", None)
            if getattr(device, "type", None) == "cuda":
                stream = None
                start_event = None
                end_event = None
                device_index = None
                try:
                    stream = torch.cuda.current_stream(device=device)
                    device_index = getattr(device, "index", None)
                    if device_index is None:
                        device_index = torch.cuda.current_device()
                    start_event = torch.cuda.Event(enable_timing=True)
                    end_event = torch.cuda.Event(enable_timing=True)
                    start_event.record(stream)
                except Exception:
                    start_event = None
                    end_event = None

                result = fn(self, *args, **kwargs)
                if start_event is not None and end_event is not None and stream is not None:
                    try:
                        end_event.record(stream)
                        _record_spec_decode_cuda_timing(
                            bucket, device_index, start_event, end_event
                        )
                    except Exception:
                        pass
                return result

            start = time.perf_counter()
            try:
                return fn(self, *args, **kwargs)
            finally:
                _record_spec_decode_cpu_timing(bucket, time.perf_counter() - start)

        return wrapped

    return decorator


def patch_vllm_spec_decode_timing() -> None:
    global _SPEC_DECODE_TIMING_PATCHED
    if _SPEC_DECODE_TIMING_PATCHED:
        return

    with _SPEC_DECODE_TIMING_PATCH_LOCK:
        if _SPEC_DECODE_TIMING_PATCHED:
            return

        from vllm.v1.worker.gpu_model_runner import GPUModelRunner

        GPUModelRunner.execute_model = _time_spec_decode_method("verifier")(
            GPUModelRunner.execute_model
        )
        GPUModelRunner.propose_draft_token_ids = _time_spec_decode_method("draft")(
            GPUModelRunner.propose_draft_token_ids
        )
        _SPEC_DECODE_TIMING_PATCHED = True
