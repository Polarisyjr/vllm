# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cross-batch drafter microbatches: config, scheduler, deferred collection,
and SLO cycle pacing under adaptive verification."""

from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.config import SpeculativeConfig
from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.drafter.protocol import pack_reply
from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
    AdaptiveVerificationManager,
    resolve_slo_policy,
)
from vllm.v1.worker.gpu.spec_decode.remote.speculator import (
    RemoteSpeculator,
    _Submitted,
)

K = 3


# --------------------------------------------------------------------- config


def test_microbatches_config_validation():
    spec = SpeculativeConfig(
        num_speculative_tokens=K,
        drafter_endpoint="host:7700",
        drafter_microbatches=2,
    )
    assert spec.method == "remote" and spec.drafter_microbatches == 2

    with pytest.raises(ValueError, match=">= 1"):
        SpeculativeConfig(
            num_speculative_tokens=K,
            drafter_endpoint="host:7700",
            drafter_microbatches=0,
        )
    with pytest.raises(ValueError, match="requires drafter_endpoint"):
        SpeculativeConfig(
            method="ngram",
            prompt_lookup_max=3,
            num_speculative_tokens=K,
            drafter_microbatches=2,
        )


def test_structured_outputs_are_refused_with_microbatches():
    """The scheduler checks a step against the grammar before its drafts are
    collected, so it would check the drafts of the step before."""

    def spec(microbatches):
        return SpeculativeConfig(
            num_speculative_tokens=K,
            drafter_endpoint="host:7700",
            drafter_microbatches=microbatches,
        )

    constrained = SamplingParams(structured_outputs=StructuredOutputsParams(regex="a+"))
    with pytest.raises(VLLMValidationError, match="drafter_microbatches"):
        constrained._validate_spec_decode(spec(2))
    constrained._validate_spec_decode(spec(1))
    SamplingParams()._validate_spec_decode(spec(2))


# ------------------------------------------------------------ AsyncScheduler


def _fake_request(req_id: str, is_prefill_chunk: bool = False):
    return SimpleNamespace(
        request_id=req_id,
        is_prefill_chunk=is_prefill_chunk,
        use_structured_output=False,
        num_output_placeholders=0,
        spec_token_ids=[],
        next_decode_eligible_step=0,
        drafter_group=None,
    )


def _fake_async_scheduler(num_groups: int = 2):
    sched = AsyncScheduler.__new__(AsyncScheduler)
    sched.num_drafter_groups = num_groups
    sched.use_v2_model_runner = True
    sched.num_sampled_tokens_per_step = 1
    sched._spec_token_placeholders = [-1] * K
    sched.current_step = 0
    sched.requests = {}
    sched.running = []
    return sched


def _step_scheduler(sched: AsyncScheduler):
    """Simulate one `schedule()` pass over `sched.running`."""
    sched.current_step += 1
    scheduled: dict[str, int] = {}
    spec_tokens: dict[str, list[int]] = {}
    for req in sched.running:
        if (
            not req.is_prefill_chunk
            and sched.current_step < req.next_decode_eligible_step
        ):
            continue
        scheduled[req.request_id] = 1 if req.is_prefill_chunk else 1 + K
        if not req.is_prefill_chunk and req.drafter_group is not None:
            spec_tokens[req.request_id] = [-1] * K
        # Finish prefill on this pass.
        req.is_prefill_chunk = False
    out = SimpleNamespace(
        num_scheduled_tokens=scheduled,
        scheduled_spec_decode_tokens=spec_tokens,
        num_spec_tokens_to_schedule=K,
        pending_structured_output_tokens=False,
    )
    # Bypass Scheduler._update_after_schedule; we already flipped is_prefill_chunk.
    AsyncScheduler._update_after_schedule(sched, out)
    return list(scheduled)


class _NoopBaseScheduler:
    def _update_after_schedule(self, scheduler_output):
        pass


def test_single_request_runs_without_empty_bubbles(monkeypatch):
    monkeypatch.setattr(Scheduler, "_update_after_schedule", lambda self, out: None)
    sched = _fake_async_scheduler(num_groups=2)
    r0 = _fake_request("r0", is_prefill_chunk=True)
    sched.requests["r0"] = r0
    sched.running = [r0]

    for _ in range(5):
        assert _step_scheduler(sched) == ["r0"]


def test_requests_split_evenly_and_rebalance_when_a_group_drains(monkeypatch):
    monkeypatch.setattr(Scheduler, "_update_after_schedule", lambda self, out: None)
    sched = _fake_async_scheduler(num_groups=2)
    reqs = [_fake_request(f"r{i}", is_prefill_chunk=True) for i in range(8)]
    sched.requests = {r.request_id: r for r in reqs}
    sched.running = list(reqs)

    # Step 1 prefills all 8 and splits them 4 / 4 across groups 0 and 1.
    assert len(_step_scheduler(sched)) == 8
    g0 = _step_scheduler(sched)
    g1 = _step_scheduler(sched)
    assert len(g0) == 4 and len(g1) == 4
    assert set(g0).isdisjoint(g1)
    # Next turn repeats the exact alternation.
    assert _step_scheduler(sched) == g0
    assert _step_scheduler(sched) == g1

    # All 4 requests in g1 finish; the next g0 pass rebalances 4 -> 2 + 2.
    sched.running = [r for r in sched.running if r.request_id in g0]
    for rid in g1:
        del sched.requests[rid]
    assert len(_step_scheduler(sched)) == 4  # g0 runs and shifts 2 to group 1
    # Step 7 (g1's turn) is still empty while the 2 moved requests sit out one
    # turn; from step 8 onward both groups run 2 requests per pass.
    _step_scheduler(sched)
    b0 = _step_scheduler(sched)
    b1 = _step_scheduler(sched)
    assert len(b0) == 2 and len(b1) == 2 and set(b0).isdisjoint(b1)


@pytest.mark.parametrize("first_step", [1, 2, 3, 4])
@pytest.mark.parametrize("num_reqs", [2, 3, 8])
def test_requests_that_start_together_split_evenly(monkeypatch, first_step, num_reqs):
    """Whatever the step in which the first requests start to decode, the
    request that finds nobody decoding runs as the group of the next step and
    the others line up against it: no pass with everybody, no empty pass."""
    monkeypatch.setattr(Scheduler, "_update_after_schedule", lambda self, out: None)
    sched = _fake_async_scheduler(num_groups=2)
    sched.current_step = first_step - 1
    reqs = [_fake_request(f"r{i}", is_prefill_chunk=True) for i in range(num_reqs)]
    sched.requests = {r.request_id: r for r in reqs}
    sched.running = list(reqs)

    assert len(_step_scheduler(sched)) == num_reqs  # the last prefill chunks
    for _ in range(3):
        a, b = _step_scheduler(sched), _step_scheduler(sched)
        assert set(a).isdisjoint(b) and len(a) + len(b) == num_reqs
        assert abs(len(a) - len(b)) <= 1


# --------------------------------------------------------- collect_drafts + AV


class _FakeFifoRouter:
    def __init__(self):
        self.queue = deque()

    def submit_fake(self, drafts, confs):
        token = object()
        self.queue.append((token, pack_reply(drafts, confs)))
        return token

    def collect(self, pending):
        expected, reply = self.queue.popleft()
        assert pending is expected, "collected out of FIFO order!"
        return reply

    def release(self, sessions):
        pass

    def open(self, session, endpoint=None):
        pass


def _fake_remote_speculator(router: _FakeFifoRouter):
    spec = RemoteSpeculator.__new__(RemoteSpeculator)
    spec.device = torch.device("cpu")
    spec.num_speculative_steps = K
    spec.deferred = True
    spec.drafters = router
    spec._prefixes = {}
    spec._draft_tokens = {}
    spec._submitted = []
    return spec


class _RecordingAV:
    def __init__(self, max_reqs: int):
        self.conf = torch.ones(max_reqs, K, dtype=torch.float32)
        self.published = 0

    def update_slot_confidences(self, rows, confs):
        self.conf[rows] = confs

    def publish_confidences(self):
        self.published += 1


def test_collect_drafts_preserves_fifo_and_protects_reused_slots():
    router = _FakeFifoRouter()
    spec = _fake_remote_speculator(router)
    av = _RecordingAV(max_reqs=6)
    draft_tokens = torch.full((6, K), -9, dtype=torch.int64)

    # Submit group 0 (slots 0, 1) then group 1 (slots 2, 3).
    p0 = router.submit_fake(
        torch.tensor([[10, 11, 12], [20, 21, 22]]),
        torch.tensor([[0.9, 0.8, 0.7], [0.6, 0.5, 0.4]]),
    )
    spec._submitted.append(_Submitted(p0, K, [0, 1], [True, True]))
    p1 = router.submit_fake(
        torch.tensor([[30, 31, 32], [40, 41, 42]]),
        torch.tensor([[0.3, 0.2, 0.1], [0.8, 0.7, 0.6]]),
    )
    spec._submitted.append(_Submitted(p1, K, [2, 3], [True, True]))

    # Slot 1 finishes and is immediately reused by a new request whose drafts
    # should NOT be overwritten by p0's stale reply.
    spec.on_request_removed(1)
    draft_tokens[1] = torch.tensor([99, 99, 99])
    av.conf[1] = torch.tensor([1.0, 1.0, 1.0])
    spec.on_request_added(1, [1, 2, 3], 0, None)

    # Suppose group 1 (slots 2, 3) runs first (group 0 skipped a prefill-heavy
    # step): collect_drafts must drain p0 THEN p1 in FIFO order, keeping p0's
    # live slot 0, protecting reused slot 1, and delivering slots 2 & 3.
    spec.collect_drafts([2, 3], draft_tokens, av)
    assert len(router.queue) == 0 and spec._submitted == []
    assert draft_tokens[0].tolist() == [10, 11, 12]
    assert draft_tokens[1].tolist() == [99, 99, 99]
    assert draft_tokens[2].tolist() == [30, 31, 32]
    assert draft_tokens[3].tolist() == [40, 41, 42]
    assert torch.allclose(av.conf[0], torch.tensor([0.9, 0.8, 0.7]))
    assert torch.allclose(av.conf[1], torch.tensor([1.0, 1.0, 1.0]))
    assert torch.allclose(av.conf[2], torch.tensor([0.3, 0.2, 0.1]))
    assert av.published == 1


def test_collect_drafts_drains_dead_warmup_step_on_empty_batch():
    router = _FakeFifoRouter()
    spec = _fake_remote_speculator(router)
    draft_tokens = torch.full((4, K), -1, dtype=torch.int64)
    p = router.submit_fake(torch.tensor([[7, 8, 9]]), torch.tensor([[0.5, 0.5, 0.5]]))
    spec._submitted.append(_Submitted(p, K, [0], [True]))
    spec.on_request_removed(0)

    # Empty cleanup step (as in warmup.py): drains the wire, writes nothing.
    spec.collect_drafts([], draft_tokens, None)
    assert len(router.queue) == 0 and spec._submitted == []
    assert (draft_tokens == -1).all()


# --------------------------------------------------------- SLO cycle under m=2


def test_slo_cycle_scales_with_microbatches_and_tracks_measured_gaps(monkeypatch):
    num_reqs = 4
    mgr = AdaptiveVerificationManager.__new__(AdaptiveVerificationManager)
    mgr.num_speculative_steps = K
    mgr._drafter_microbatches = 2
    mgr._slo_step_ms = 12.0
    mgr._slo_cycle_ms = 0.0
    mgr._slo_last_seen_ms = np.full(num_reqs, np.nan, dtype=np.float64)
    mgr._slo_file = None
    mgr._slo_active = True
    mgr._slo_policy = resolve_slo_policy(None)
    mgr._slo_tpot_ms = np.full(num_reqs, 10.0)
    mgr._slo_start_ms = np.full(num_reqs, np.nan)
    mgr._slo_start_len = np.zeros(num_reqs)
    mgr._slo_target_len_np = np.full(num_reqs, np.nan, dtype=np.float32)
    mgr._slo_prev_target_np = np.full(num_reqs, np.nan, dtype=np.float32)
    mgr._slo_target_len = torch.full((num_reqs,), float("nan"))

    # Cold start before a request has been seen twice: 2 * 12 = 24 ms.
    assert mgr._request_cycle_ms() == pytest.approx(24.0)

    clock = [1.0]
    monkeypatch.setattr(
        "vllm.v1.worker.gpu.spec_decode.adaptive_verification.time.perf_counter",
        lambda: clock[0],
    )
    slots = np.array([0, 2])
    dec = np.array([True, True])
    mgr._update_slo_targets(slots, dec)
    # 30 ms later the same microbatch runs again: measured cycle becomes 30 ms.
    clock[0] = 1.030
    mgr._update_slo_targets(slots, dec)
    assert mgr._request_cycle_ms() == pytest.approx(30.0)


def test_slo_holds_a_group_to_the_target_of_its_own_pass(monkeypatch):
    """The lengths the budget reads are current for a request that sat the
    last pass out, and one pass old for a request that ran in it."""
    num_reqs = 2
    mgr = AdaptiveVerificationManager.__new__(AdaptiveVerificationManager)
    mgr.num_speculative_steps = K
    mgr._drafter_microbatches = 2
    mgr._slo_step_ms = 10.0
    mgr._slo_cycle_ms = 20.0
    mgr._slo_last_seen_ms = np.full(num_reqs, np.nan, dtype=np.float64)
    mgr._slo_pass = 0
    mgr._slo_last_pass = np.full(num_reqs, -2, dtype=np.int64)
    mgr._slo_file = None
    mgr._slo_active = True
    mgr._slo_policy = resolve_slo_policy(None)
    mgr._slo_tpot_ms = np.full(num_reqs, 10.0)
    mgr._slo_start_ms = np.full(num_reqs, np.nan)
    mgr._slo_start_len = np.zeros(num_reqs)
    mgr._slo_target_len_np = np.full(num_reqs, np.nan, dtype=np.float32)
    mgr._slo_prev_target_np = np.full(num_reqs, np.nan, dtype=np.float32)
    mgr._slo_target_len = torch.full((num_reqs,), float("nan"))
    clock = [1.0]
    monkeypatch.setattr(
        "vllm.v1.worker.gpu.spec_decode.adaptive_verification.time.perf_counter",
        lambda: clock[0],
    )

    def size(slots, at_ms):
        clock[0] = 1.0 + at_ms / 1e3
        mgr._slo_pass += 1  # publish_confidences, once per step
        slots = np.array(slots)
        mgr._update_slo_targets(slots, np.ones(len(slots), dtype=bool))
        return mgr._slo_prev_target_np[slots], mgr._slo_target_len_np[slots].copy()

    # Two groups take turns, 10 ms a pass. A first decode step has no target
    # to be held to.
    held, target_a = size([0], 0)
    assert np.isnan(held[0])
    size([1], 10)
    # Request 0 sat the pass of request 1 out: its lengths are current and it
    # is held to the target of this pass, not to the one of a turn ago.
    held, now_a = size([0], 20)
    assert held[0] == pytest.approx(now_a[0]) and now_a[0] > target_a[0]
    # Both run in every pass (too few requests to split): a request's lengths
    # are a pass old and it is held to its target of that pass.
    held, later = size([0, 1], 30)
    assert held[0] == pytest.approx(now_a[0]) and later[0] > now_a[0]
    # A step with prefill only: nothing is sized, the lengths are published.
    # Request 0 did not decode in it, so its lengths are current again.
    mgr._slo_pass += 1
    held, after = size([0], 50)
    assert held[0] == pytest.approx(after[0]) and after[0] > later[0]
