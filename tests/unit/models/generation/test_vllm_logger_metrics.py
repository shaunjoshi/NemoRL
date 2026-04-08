# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import asyncio
import types

import ray

from nemo_rl.models.generation.vllm import VllmGeneration
from nemo_rl.models.generation.vllm import spec_decode_timing
from nemo_rl.models.generation.vllm.vllm_worker_async import VllmAsyncGenerationWorker


class _FakeWorkerGroup:
    def __init__(self):
        self.dp_size = 2
        self.single_worker_calls = []
        self.all_worker_calls = []

    def get_dp_leader_worker_idx(self, dp_idx: int) -> int:
        return dp_idx + 10

    def run_single_worker_single_data(self, method_name: str, worker_idx: int):
        self.single_worker_calls.append((method_name, worker_idx))
        return f"ref-{worker_idx}"

    def run_all_workers_single_data(self, method_name: str, run_rank_0_only_axes):
        self.all_worker_calls.append((method_name, tuple(run_rank_0_only_axes)))
        return ["clear-ref"]


def _build_generation() -> tuple[VllmGeneration, _FakeWorkerGroup]:
    generation = VllmGeneration.__new__(VllmGeneration)
    generation.cfg = {
        "vllm_cfg": {
            "enable_vllm_metrics_logger": True,
            "async_engine": True,
        }
    }
    worker_group = _FakeWorkerGroup()
    generation.worker_group = worker_group
    generation.shutdown = lambda: None
    return generation, worker_group


def test_get_vllm_logger_metrics_collects_async_timing(monkeypatch):
    generation, worker_group = _build_generation()
    stats_by_ref = {
        "ref-10": {
            "inflight_batch_sizes": [1, 2],
            "num_pending_samples": [0, 1],
            "spec_decode_verifier_time_seconds": 1.5,
            "spec_decode_draft_time_seconds": 0.5,
            "spec_decode_accepted_tokens": [10, 12],
        },
        "ref-11": {
            "inflight_batch_sizes": [3],
            "num_pending_samples": [0],
            "spec_decode_verifier_time_seconds": 2.5,
            "spec_decode_draft_time_seconds": 0.0,
            "spec_decode_proposed_tokens": [20, 21],
        },
    }
    monkeypatch.setattr(ray, "get", lambda refs: [stats_by_ref[ref] for ref in refs])

    metrics = generation.get_vllm_logger_metrics()

    assert worker_group.single_worker_calls == [
        ("get_vllm_logger_metrics_async", 10),
        ("get_vllm_logger_metrics_async", 11),
    ]
    assert metrics["spec_decode_verifier_time_seconds"] == {0: 1.5, 1: 2.5}
    assert metrics["spec_decode_draft_time_seconds"] == {0: 0.5, 1: 0.0}
    assert metrics["spec_decode_accepted_tokens"] == {0: [10, 12]}
    assert metrics["spec_decode_proposed_tokens"] == {1: [20, 21]}


def test_clear_vllm_logger_metrics_uses_async_method(monkeypatch):
    generation, worker_group = _build_generation()
    ray_get_calls = []

    def fake_ray_get(refs):
        ray_get_calls.append(refs)
        return [True]

    monkeypatch.setattr(ray, "get", fake_ray_get)

    generation.clear_vllm_logger_metrics()

    assert worker_group.all_worker_calls == [
        ("clear_vllm_logger_metrics_async", ("tensor_parallel", "pipeline_parallel"))
    ]
    assert ray_get_calls == [["clear-ref"]]


def test_post_init_async_enables_internal_spec_decode_timing():
    class _FakeAsyncLLM:
        def __init__(self):
            self.calls = []

        async def collective_rpc(self, method_name: str, args):
            self.calls.append((method_name, args))
            if method_name == "report_device_id":
                return ["uuid-0"]
            return [True]

    worker = VllmAsyncGenerationWorker.__new__(VllmAsyncGenerationWorker)
    worker.cfg = {
        "vllm_cfg": {
            "async_engine": True,
            "enable_vllm_metrics_logger": True,
        }
    }
    worker.llm = _FakeAsyncLLM()

    asyncio.run(worker.post_init_async())

    assert worker.llm.calls == [
        ("enable_spec_decode_step_timing_metrics", ()),
        ("report_device_id", ()),
    ]
    assert worker.vllm_device_ids == ["uuid-0"]


def test_spec_decode_timing_records_only_when_enabled(monkeypatch):
    class _SpecConfig:
        def uses_draft_model(self) -> bool:
            return True

    self_obj = types.SimpleNamespace(
        speculative_config=_SpecConfig(),
        device=types.SimpleNamespace(type="cpu"),
    )

    def inner(self):
        return "ok"

    wrapped = spec_decode_timing._time_spec_decode_method("verifier")(inner)

    spec_decode_timing.disable_spec_decode_step_timing_metrics()
    spec_decode_timing.clear_spec_decode_step_timing_metrics()
    assert wrapped(self_obj) == "ok"
    assert spec_decode_timing.get_spec_decode_step_timing_metrics() == {
        "spec_decode_verifier_time_seconds": 0.0,
        "spec_decode_draft_time_seconds": 0.0,
    }

    perf_counter_values = iter([10.0, 10.25])
    monkeypatch.setattr(
        spec_decode_timing.time,
        "perf_counter",
        lambda: next(perf_counter_values),
    )
    spec_decode_timing.enable_spec_decode_step_timing_metrics()
    try:
        assert wrapped(self_obj) == "ok"
        metrics = spec_decode_timing.get_spec_decode_step_timing_metrics()
        assert metrics["spec_decode_verifier_time_seconds"] == 0.25
        assert metrics["spec_decode_draft_time_seconds"] == 0.0
    finally:
        spec_decode_timing.disable_spec_decode_step_timing_metrics()
        spec_decode_timing.clear_spec_decode_step_timing_metrics()
