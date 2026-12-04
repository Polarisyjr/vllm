# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Adaptive verification for DSpark speculative decoding."""

import json
import math
import os
import time
from collections import defaultdict, deque
from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

import vllm.envs as envs
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.parallel_state import get_tp_group
from vllm.logger import init_logger
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.utils import CpuGpuBuffer
from vllm.v1.worker.gpu.async_utils import StepTimingSample, stream
from vllm.v1.worker.gpu.attn_utils import (
    get_query_lens_mismatch_unsupported_backend,
    get_varlen_cudagraph_unsupported_backend,
)

logger = init_logger(__name__)
_PROFILE_REPLAYS = 5

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.states import RequestState
    from vllm.v1.worker.utils import AttentionGroup


def resolve_adaptive_cudagraph_mode(
    mode: CUDAGraphMode, *, piecewise_capture_available: bool
) -> CUDAGraphMode:
    """Select a separate decode route for variable-length verification."""
    assert mode.has_full_cudagraphs()
    if mode == CUDAGraphMode.FULL_DECODE_ONLY or not piecewise_capture_available:
        return CUDAGraphMode.FULL_DECODE_ONLY
    return CUDAGraphMode.FULL_AND_PIECEWISE


def _assign_draft_token_budget(
    confidence_probs: torch.Tensor,
    idx_mapping: torch.Tensor,
    capacities: torch.Tensor,
    draft_budget: int,
    num_steps: int,
) -> None:
    """Admit the globally best `draft_budget` draft slots, in place.

    Every (request, step) slot is scored by its survival probability, the running
    product of that request's per-position confidences, and the highest scores win.
    Survival only decreases along a request, so a global top-k always admits
    continuously along steps with a request.

    `capacities` enters holding each request's scheduled draft count (which bounds its
    eligible slots) and leaves holding the admitted count. The caller only calls this
    when `draft_budget < capacities.sum()`, so every winner is a real draft slot.
    """
    survival = confidence_probs[idx_mapping].cumprod(dim=1)
    steps = torch.arange(num_steps, device=survival.device)
    # Out-of-range slots score -inf so they never outrank a real draft.
    out_of_range = steps[None, :] >= capacities[:, None]
    survival = survival.masked_fill(out_of_range, -float("inf"))
    flat = survival.flatten()
    winners = flat.topk(draft_budget).indices
    admitted = torch.zeros_like(flat, dtype=torch.bool).index_fill_(0, winners, True)
    torch.sum(admitted.view_as(survival), dim=1, dtype=capacities.dtype, out=capacities)


_assign_draft_token_budget_compiled = torch.compile(
    _assign_draft_token_budget, dynamic=True
)


# How adaptive verification treats requests that carry a TPOT SLO
# (SamplingParams.extra_args["slo_tpot_ms"]). A request is lagging when the
# one token every step guarantees does not keep it on pace, and ahead when it
# has produced `margin` tokens more than its SLO asks for.
SLO_POLICY_DEFAULTS: dict[str, Any] = {
    # Off: requests are ranked and the budget is sized as without SLOs.
    "enabled": True,
    # Ranking: a candidate competes with its survival probability times the
    # weight of its request, `wl` if lagging and `wd` if ahead. A request
    # ahead gives way only in a step where a lagging request has a draft to
    # take the slot with: among requests that are all on pace, the ranking
    # is the plain one.
    "wl": 2.0,
    "wd": 0.5,
    "margin": 10.0,
    # A request's pace is judged this many step periods ahead of the moment
    # the budget is sized.
    "lead_steps": 1.0,
    # Budget: candidates of requests ahead count `budget_wd` (default: `wd`)
    # of their expected token when the budget is sized, so the step gets
    # shorter; only while at least `budget_gate` of the SLO requests lag (and
    # are not given up, see `max_need`).
    "discount_budget": True,
    "budget_wd": None,
    "budget_gate": 0.1,
    # Optional low-loss open-loop controls (all off by default so stock
    # behavior is unchanged unless explicitly enabled):
    # Boost only prefix positions whose prior expected output < need (cutoff c_i).
    "prefix_only": False,
    # Protect ahead-donor candidates with survival > donor_s_min (1.0 = off).
    "donor_s_min": 1.0,
    # Guardrails: skip boosting candidates with survival < min_s (0 = off)
    # or requests behind by more than max_need tokens (0 = off).
    "min_s": 0.0,
    "max_need": 0.0,
    # Loss controller: keeps the tokens per ms a step is expected to yield
    # within max_loss of the step the plain rule would run (0 = off), by
    # scaling `wl` and `wd` toward 1. The scale grows by up to adapt_lr a
    # step while the loss is below max_loss, and shrinks in proportion to
    # the excess, by half at most, when it is above.
    "max_loss": 0.0,
    "adapt_lr": 0.2,
    # Guard: the strength falls linearly to 0 as the load moves from sat_lo to
    # sat_hi (both 0 = off). The load is the pace the SLOs ask of a step over
    # the pace the step delivers: tokens a request must commit in one step
    # period (period / TPOT SLO, averaged over the requests) over the tokens a
    # request is expected to commit, smoothed over about 100 steps. Well below
    # 1 the engine has pace to spare and moving slots helps those behind; near
    # 1 it has none to move. It needs no limit on the number of requests.
    "sat_lo": 0.0,
    "sat_hi": 0.0,
}
# Steps between two looks at the policy file.
_SLO_RELOAD_STEPS = 32


def _policy_number(key: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"SLO policy: {key} must be a finite number.")
    if not math.isfinite(value):
        raise ValueError(f"SLO policy: {key} must be a finite number.")
    return float(value)


def _request_slo_tpot_ms(value: Any) -> float:
    """The TPOT SLO of a request in ms, 0 for none. `value` is what the client
    sent: anything that is no finite number counts as none."""
    if value is None:
        return 0.0
    tpot = math.nan
    if isinstance(value, (int, float, str)) and not isinstance(value, bool):
        try:
            tpot = float(value)
        except ValueError:
            pass
    if math.isfinite(tpot):
        return max(tpot, 0.0)
    logger.warning_once(
        "Adaptive verification: a request's slo_tpot_ms is not a finite "
        "number; such requests are served without an SLO."
    )
    return 0.0


def resolve_slo_policy(
    policy: dict[str, Any] | None, base: dict[str, Any] | None = None
) -> dict[str, Any]:
    """`policy` over `base` (default: the defaults), checked."""
    resolved = dict(SLO_POLICY_DEFAULTS if base is None else base)
    policy = policy or {}
    unknown = sorted(set(policy) - set(SLO_POLICY_DEFAULTS))
    if unknown:
        raise ValueError(
            f"Unknown adaptive-verification SLO policy keys {unknown}; the keys "
            f"are {sorted(SLO_POLICY_DEFAULTS)}."
        )
    resolved.update(policy)
    for key in ("enabled", "discount_budget", "prefix_only"):
        if not isinstance(resolved[key], bool):
            raise ValueError(f"SLO policy: {key} must be true or false.")
    for key in (
        "wl", "wd", "margin", "lead_steps", "budget_gate", "donor_s_min",
        "min_s", "max_need", "max_loss", "adapt_lr", "sat_lo", "sat_hi",
    ):
        resolved[key] = _policy_number(key, resolved[key])
    if resolved["budget_wd"] is not None:
        resolved["budget_wd"] = _policy_number("budget_wd", resolved["budget_wd"])
    if resolved["wl"] < 1.0 or not 0.0 < resolved["wd"] <= 1.0:
        raise ValueError("SLO policy: wl must be >= 1 and wd in (0, 1].")
    if resolved["budget_wd"] is not None and not 0.0 < resolved["budget_wd"] <= 1.0:
        raise ValueError("SLO policy: budget_wd must be in (0, 1].")
    if resolved["margin"] < 0.0 or not 0.0 <= resolved["budget_gate"] <= 1.0:
        raise ValueError("SLO policy: margin must be >= 0, budget_gate in [0, 1].")
    if resolved["lead_steps"] < 0.0:
        raise ValueError("SLO policy: lead_steps must be >= 0.")
    for key in ("donor_s_min", "min_s"):
        if not 0.0 <= resolved[key] <= 1.0:
            raise ValueError("SLO policy: donor_s_min and min_s must be in [0, 1].")
    if (
        resolved["max_need"] < 0.0
        or resolved["max_loss"] < 0.0
        or resolved["adapt_lr"] <= 0.0
    ):
        raise ValueError(
            "SLO policy: max_need, max_loss must be >= 0 and adapt_lr > 0."
        )
    if resolved["sat_lo"] < 0.0 or resolved["sat_hi"] < resolved["sat_lo"] or (
        resolved["sat_hi"] > 0.0 and resolved["sat_hi"] == resolved["sat_lo"]
    ):
        raise ValueError("SLO policy: must satisfy 0 <= sat_lo < sat_hi, or both 0.")
    return resolved


def _assign_draft_token_budget_slo(
    confidence_probs: torch.Tensor,
    idx_mapping: torch.Tensor,
    capacities: torch.Tensor,
    draft_budget: int,
    num_steps: int,
    slo_target_len: torch.Tensor,
    total_len: torch.Tensor,
    weights: torch.Tensor,
) -> None:
    """`_assign_draft_token_budget` with the ranking tilted by each request's
    pace against its TPOT SLO; the budget itself is unchanged.

    `slo_target_len` is the length a request must have reached when this step
    ends to be on pace (NaN without an SLO), so `need` is the number of tokens
    it has to commit in this step. `weights` holds, as `_pack_slo_weights`
    orders them, the weight of a lagging request (need > 1), the weight of one
    that is ahead (need < -margin), the margin, and the optional controls
    prefix_only, max_need, min_s and donor_s_min. A request's weighted scores
    still only decrease along its drafts, so the admitted candidates form a
    prefix of them.
    """
    survival = confidence_probs[idx_mapping].cumprod(dim=1)
    steps = torch.arange(num_steps, device=survival.device)
    out_of_range = steps[None, :] >= capacities[:, None]
    need = slo_target_len[idx_mapping] - total_len[idx_mapping].to(
        slo_target_len.dtype
    )
    wl, wd, margin, prefix_only, max_need, min_s, donor_s_min = weights.unbind()
    # NaN compares false both ways: requests without an SLO keep weight 1.
    is_lag = need > 1.0
    is_lag = torch.where(max_need > 0.0, is_lag & (need <= max_need), is_lag)
    is_ahead = need < -margin
    prior_expected = 1.0 + survival.cumsum(dim=1) - survival
    pos_need = torch.where(
        prefix_only > 0.5,
        prior_expected < need[:, None],
        torch.ones_like(survival, dtype=torch.bool),
    )
    lag_pos = is_lag[:, None] & pos_need & (survival >= min_s)
    # Nobody to give way to: no request ahead is held back.
    any_lag = (lag_pos & ~out_of_range).any()
    ahead_pos = is_ahead[:, None] & (survival <= donor_s_min) & any_lag
    score = torch.where(
        lag_pos,
        survival * wl,
        torch.where(ahead_pos, survival * wd, survival),
    ).masked_fill(out_of_range, -float("inf"))
    flat = score.flatten()
    winners = flat.topk(draft_budget).indices
    admitted = torch.zeros_like(flat, dtype=torch.bool).index_fill_(0, winners, True)
    torch.sum(admitted.view_as(survival), dim=1, dtype=capacities.dtype, out=capacities)


_assign_draft_token_budget_slo_compiled = torch.compile(
    _assign_draft_token_budget_slo, dynamic=True
)


def build_cost_tables_from_curves(
    draft_curve: list[tuple[int, float]],
    verify_curve: list[tuple[int, float]],
    max_num_reqs: int,
    max_batch_tokens: int,
    cudagraph_limit: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build cost tables: graph-padded below the capture limit, smooth above.

    Args:
        draft_curve: (size, cost) samples for the draft model.
        verify_curve: (size, cost) samples for the verify model.
        max_num_reqs: Largest request count to build a table for.
        max_batch_tokens: Largest token count to build a table for.
        cudagraph_limit: Largest cudagraph-captured size. At or below it,
            execution pads up to the next captured size, so cost is a step
            function. Above it there is no padding, so cost is continuous.

    """

    def build_table(limit: int, curve: list[tuple[int, float]]) -> np.ndarray:
        xs, ys = np.asarray(curve, dtype=np.float64).T
        ys = np.maximum.accumulate(ys)
        values = np.arange(limit + 1)
        # Execution pads to the next captured size, so cost is a step
        # function of the padded size: smooth interpolation would invent
        # marginal per-token costs that don't exist within a pad bucket.
        idx = np.searchsorted(xs, values, side="left")
        result = ys[np.minimum(idx, len(xs) - 1)]
        # Past the capture limit nothing pads, so cost really is continuous in
        # size; snapping to the next profiled point overestimates badly when
        # the profiled points are far apart. Interpolate only between points
        # that are themselves past the limit: crossing the limit loses
        # cudagraphs entirely, which is a genuine discontinuity, so the first
        # point above it must not be blended with the last one below.
        if cudagraph_limit:
            smooth = values > cudagraph_limit
            above = xs > cudagraph_limit
            if smooth.any() and above.any():
                result[smooth] = np.interp(values[smooth], xs[above], ys[above])
        if len(xs) > 1:
            after = values > xs[-1]
            slope = (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
            result[after] = ys[-1] + slope * (values[after] - xs[-1])
        return result

    draft_table = np.maximum(build_table(max_num_reqs, draft_curve), 0.0)
    verify_table = np.maximum(build_table(max_batch_tokens, verify_curve), 1e-6)
    return draft_table, verify_table


# Token counts (target query tokens of a step) at which the cost of one more
# token may change.
_COST_KNOTS = np.array([0, 64, 128, 256, 512, 1024, 2048], dtype=np.float64)
_NUM_COST_FEATURES = 3 + len(_COST_KNOTS) + 4
# Samples kept per (request count, tokens per request, prefill size) bucket.
_BUCKET_SAMPLES = 32
_REFIT_INTERVAL = 256
_MIN_FIT_SAMPLES = 128
# Prefill-mixed samples needed before the model prices such steps.
_MIN_MIXED_SAMPLES = 32
# Horizon (in steps) of the long-run rate the "rate" objective prices time at.
_RATE_DECAY = 1.0 - 1.0 / 256.0
_MIN_RATE_MS = 500.0
# A decode step this many usual periods long ended in an idle engine.
_RATE_GAP_STEPS = 10.0


class OnlineStepCostModel:
    """Period of a step, fitted from the steps being served.

    The startup profile prices a step by its total token count alone, on
    synthetic batches that grow the token count by adding requests at a fixed
    context. A live step with the same token count but fewer requests or
    another context costs something else, and the budget only depends on how
    the cost moves with the budget, which is where that table is least
    accurate.

    This model prices the whole period of a step, from the start of its
    forward pass to the start of the next one: verification, sampling, and
    whatever the target waits for in between, such as the drafts of a drafter
    in the same process or the reply of a drafter engine. That is the
    denominator of the throughput the budget maximizes.

        step_ms = a + b*num_reqs + c*context          (what the batch costs anyway)
                + g(num_tokens)                       (what verifying more costs)
                + p + q*prefill_tokens                (steps that also prefill)
                + r*[num_tokens > graph limit]        (steps too large for a CUDA graph)

    with g piecewise linear. The model is linear in its coefficients, so a
    small least-squares fit on relative error suffices. Samples are kept in a
    ring per batch shape, so the fit stays balanced across the shapes seen so
    far instead of collapsing onto the current operating point.
    """

    def __init__(self) -> None:
        self._buckets: dict[tuple[int, int, int], deque] = {}
        self.num_mixed_samples = 0
        # Whether `theta` was fitted on enough of them.
        self._fit_mixed = False
        # Largest captured CUDA-graph size: larger steps run without a graph,
        # which is a jump in cost, not a slope.
        self.graph_limit = float("inf")
        self._num_new = 0
        self.num_samples = 0
        self.theta: np.ndarray | None = None
        self.rel_err = float("nan")

    def _features(
        self,
        num_reqs: float | np.ndarray,
        num_tokens: np.ndarray,
        context: float | np.ndarray,
        prefill_tokens: float | np.ndarray = 0.0,
    ) -> np.ndarray:
        """Design rows; every argument broadcasts against `num_tokens`."""
        num_tokens = np.asarray(num_tokens, dtype=np.float64)
        x = np.empty(num_tokens.shape + (_NUM_COST_FEATURES,), dtype=np.float64)
        prefill = np.asarray(prefill_tokens, dtype=np.float64)
        mixed = prefill > 0
        over = num_tokens > self.graph_limit
        x[..., 0] = 1.0
        x[..., 1] = np.asarray(num_reqs, dtype=np.float64) / 64.0
        x[..., 2] = np.asarray(context, dtype=np.float64) / 65536.0
        np.maximum(num_tokens[..., None] - _COST_KNOTS, 0.0, out=x[..., 3:-4])
        x[..., 3:-4] /= 256.0
        x[..., -4] = mixed
        x[..., -3] = prefill / 1024.0
        x[..., -2] = over
        x[..., -1] = over & mixed
        return x

    def observe(
        self,
        num_reqs: int,
        num_tokens: int,
        context: int,
        step_ms: float,
        prefill_tokens: int = 0,
    ) -> None:
        """Add one measured step. `num_tokens` counts every target query token
        (after padding to a captured graph size), `prefill_tokens` the prompt
        tokens among them, `context` the tokens the requests had computed."""
        if not (0.0 < step_ms < 1e4) or num_reqs <= 0:
            return
        key = (
            round(2 * math.log2(num_reqs)),
            (num_tokens - prefill_tokens) // num_reqs,
            prefill_tokens.bit_length() // 2,
        )
        bucket = self._buckets.get(key)
        if bucket is None:
            bucket = self._buckets[key] = deque(maxlen=_BUCKET_SAMPLES)
        bucket.append((num_reqs, num_tokens, context, prefill_tokens, step_ms))
        self.num_mixed_samples += prefill_tokens > 0
        self.num_samples += 1
        self._num_new += 1
        if self.num_samples >= _MIN_FIT_SAMPLES and (
            self._num_new >= _REFIT_INTERVAL
            # Enough prefill-mixed steps have just come in: fit them now.
            or (prefill_tokens > 0 and self.num_mixed_samples == _MIN_MIXED_SAMPLES)
        ):
            self._num_new = 0
            self._refit()

    def _refit(self) -> None:
        data = np.array(
            [sample for bucket in self._buckets.values() for sample in bucket],
            dtype=np.float64,
        )
        y = data[:, 4]
        x = self._features(data[:, 0], data[:, 1], data[:, 2], data[:, 3])
        # Relative error: only cost ratios between candidate budgets matter.
        xr = x / y[:, None]
        ones = np.ones_like(y)
        theta = self._solve(xr, ones)
        # One refit without the outliers: a step that ended in an idle engine
        # or a stall is not what the next step will cost.
        resid = np.abs(xr @ theta - 1.0)
        keep = resid <= max(0.15, 3.0 * float(np.median(resid)))
        if keep.sum() >= _MIN_FIT_SAMPLES // 2 and not keep.all():
            theta = self._solve(xr[keep], ones[keep])
            resid = np.abs(xr[keep] @ theta - 1.0)
        self.theta = theta
        self.rel_err = float(np.median(resid))
        self._fit_mixed = self.num_mixed_samples >= _MIN_MIXED_SAMPLES

    @staticmethod
    def _solve(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        # A light ridge keeps unexcited directions (e.g. the request-count
        # column while the load is constant) from drifting.
        gram = x.T @ x
        gram[np.diag_indices_from(gram)] += (
            1e-6 * len(y) * (np.trace(gram) / len(gram) + 1e-12)
        )
        return np.linalg.solve(gram, x.T @ y)

    @property
    def ready(self) -> bool:
        return self.theta is not None

    @property
    def prices_mixed(self) -> bool:
        return self.ready and self._fit_mixed

    def step_cost(
        self,
        num_reqs: int,
        num_tokens: np.ndarray,
        context: int,
        prefill_tokens: int = 0,
    ) -> np.ndarray:
        """Predicted period (ms) of a step for each candidate token count."""
        assert self.theta is not None
        cost = self._features(num_reqs, num_tokens, context, prefill_tokens) @ (
            self.theta
        )
        # Verifying more never makes a step cheaper; fit noise must not say so.
        cost = np.maximum.accumulate(cost)
        return np.maximum(cost, max(float(cost[0]), 1e-3))


class AdaptiveVerificationManager:
    # The online cost model is off unless __init__ turns it on.
    _cost_model: OnlineStepCostModel | None = None
    _pad_lut: np.ndarray | None = None
    _rate_objective = False
    _rate_step_ms = 0.0
    _log_interval = 0
    _drafter_microbatches = 1
    _slo_cycle_ms = 0.0
    _slo_last_seen_ms: np.ndarray | None = None
    _slo_pass = 0
    _slo_last_pass: np.ndarray | None = None
    # SLO-aware allocation is off until a request brings an SLO.
    _slo_seen = False
    _slo_active = False

    def __init__(
        self,
        req_states: "RequestState",
        query_start_loc: torch.Tensor,
        num_bonus_tokens: int,
        max_total_logits: int,
        cost_model: str = "profile",
        objective: str = "step",
        slo_policy: dict[str, Any] | None = None,
        drafter_microbatches: int = 1,
    ):
        self.req_states = req_states
        self.num_speculative_steps = req_states.num_speculative_steps
        device = req_states.device
        self._copy_stream = torch.cuda.Stream(device)

        self.num_bonus_tokens = num_bonus_tokens
        # Rejection sampling verifies logits in one contiguous chunk; the
        # chunked path indexes by scheduled (untrimmed) offsets and cannot
        # address the compacted layout, so the budget must fit one chunk.
        self._max_total_logits = max_total_logits
        self.query_start_loc = query_start_loc
        self.cost_tables: tuple[np.ndarray, np.ndarray] | None = None
        # Largest cudagraph-captured token count; above it nothing pads.
        self._cudagraph_limit = 0
        self._batch_budget: tuple[dict[str, int], dict[str, int], int] | None = None
        max_num_reqs = req_states.max_num_reqs
        # Current per-slot confidences
        self._confidence_probs = torch.empty(
            (max_num_reqs, self.num_speculative_steps),
            dtype=torch.float32,
            device=device,
        )
        self._batch_draft_capacity = torch.empty(
            max_num_reqs, dtype=torch.int32, device=device
        )
        self._num_non_draft_tokens = torch.empty_like(query_start_loc[:-1])
        self._cu_num_logits = torch.empty_like(query_start_loc)

        # Two D2H slots preserve stale inputs for budget selection.
        self._stale_confidences = [
            CpuGpuBuffer(
                max_num_reqs,
                self.num_speculative_steps,
                dtype=torch.float32,
                device=device,
            )
            for _ in range(2)
        ]
        self._copy_events = [torch.cuda.Event(blocking=True) for _ in range(2)]
        self._pending_resets: list[int] = []
        self._stale_idx = 0
        for slot in self._stale_confidences:
            slot.np.fill(1.0)

        # The online cost model times this rank's steps, so the ranks of a TP
        # group would size their budgets differently: they keep the startup
        # tables, which are broadcast.
        if cost_model == "online":
            if get_tp_group().world_size == 1:
                self._cost_model = OnlineStepCostModel()
            else:
                logger.warning(
                    "The online adaptive-verification cost model is limited to "
                    "tensor_parallel_size=1; using the startup cost tables."
                )
        # Long-run rate (expected tokens per measured ms) of the "rate"
        # objective, as decayed sums.
        self._rate_objective = self._cost_model is not None and objective == "rate"
        self._rate_tokens = 0.0
        self._rate_ms = 0.0
        # Usual period of a decode step, for telling idle gaps apart.
        self._rate_step_ms = 0.0
        # Step periods being timed: the batch a budget was sized for, then
        # [start event, batch] until the next step starts, then [start event,
        # batch, end event] until the GPU gets there.
        self._step_meta: tuple | None = None
        self._open_step: list | None = None
        self._timed_steps: deque[list] = deque()
        self._log_interval = envs.VLLM_ADAPTIVE_VERIFICATION_LOG_INTERVAL
        self._log_acc = np.zeros(6, dtype=np.float64)
        # Timed decode steps, and what the tables and the model said of them
        # beforehand: |predicted / measured - 1| of the period, and the ms one
        # more token costs.
        self._log_err = np.zeros(5, dtype=np.float64)

        # SLO-aware allocation. The policy starts from the speculative config
        # and follows the JSON file VLLM_ADAPTIVE_VERIFICATION_SLO_FILE names,
        # if any, whenever that file changes.
        self._slo_policy = resolve_slo_policy(slo_policy)
        self._slo_config_policy = dict(self._slo_policy)
        self._slo_file = envs.VLLM_ADAPTIVE_VERIFICATION_SLO_FILE
        self._slo_file_mtime = -1.0
        self._slo_step = 0
        # Any request with an SLO so far: until then nothing below runs.
        self._slo_seen = False
        # A request's pace is judged on this rank's clock and step period, so
        # the ranks of a TP group would rank and size differently: there the
        # requests' SLOs are ignored.
        self._slo_one_rank = get_tp_group().world_size == 1
        # Per request slot: the SLO (0 = none), when its clock started (its
        # first sampling step, NaN before), its length then, and the length
        # that keeps it on pace when the step being prepared ends.
        self._slo_tpot_ms = np.zeros(max_num_reqs, dtype=np.float64)
        self._slo_start_ms = np.full(max_num_reqs, np.nan, dtype=np.float64)
        self._slo_start_len = np.zeros(max_num_reqs, dtype=np.float64)
        self._slo_target_len_np = np.full(max_num_reqs, np.nan, dtype=np.float32)
        # The targets the stale lengths are held to: those of the step before,
        # or with drafter microbatches see _update_slo_targets.
        self._slo_prev_target_np = np.full(max_num_reqs, np.nan, dtype=np.float32)
        self._slo_target_len = torch.full(
            (max_num_reqs,), float("nan"), dtype=torch.float32, device=device
        )
        self._slo_weights = torch.zeros(7, dtype=torch.float32, device=device)
        self._slo_ctrl_scale = 1.0
        self._slo_sat_ema = 0.0
        self._slo_last_scale = -1.0
        self._slo_use_slo_kernel = False
        self._slo_eval_step = 0
        self._slo_last_eval: tuple[Any, ...] | None = None
        self._slo_stats_acc = np.zeros(8, dtype=np.float64)
        # The requests' lengths, copied to the CPU with the confidences and
        # as stale as they are: the budget is sized on them.
        self._slo_stale_len = [
            CpuGpuBuffer(max_num_reqs, dtype=torch.int32, device=device)
            for _ in range(2)
        ]
        # Period of a step, smoothed, and the inter-pass cycle of one request
        # (longer than a step when microbatches take turns).
        self._slo_step_ms = 10.0
        self._drafter_microbatches = max(1, int(drafter_microbatches))
        self._slo_cycle_ms = 0.0
        self._slo_last_seen_ms = np.full(max_num_reqs, np.nan, dtype=np.float64)
        # Steps whose lengths were published so far (publish_confidences),
        # and the last one each request decoded in.
        self._slo_pass = 0
        self._slo_last_pass = np.full(max_num_reqs, -2, dtype=np.int64)
        self._slo_log = np.zeros(3, dtype=np.float64)
        # For the log: steps, and the strength of the rule, the guard's load
        # and the expected-token loss summed over them.
        self._slo_log_ctrl = np.zeros(4, dtype=np.float64)
        self._apply_slo_policy()

    def _pack_slo_weights(self, scale: float = 1.0) -> np.ndarray:
        p = self._slo_policy
        return np.array(
            [
                1.0 + scale * (p["wl"] - 1.0),
                1.0 - scale * (1.0 - p["wd"]),
                p["margin"],
                1.0 if p["prefix_only"] else 0.0,
                p["max_need"],
                p["min_s"],
                p["donor_s_min"],
            ],
            dtype=np.float32,
        )

    def _apply_slo_policy(self) -> None:
        policy = self._slo_policy
        self._slo_ctrl_scale = 1.0
        self._slo_last_scale = -1.0
        self._slo_eval_step = 0
        self._slo_active = bool(policy["enabled"]) and self._slo_seen
        self._slo_use_slo_kernel = self._slo_active
        if self._slo_weights is not None and self._slo_active:
            async_tensor_h2d(self._pack_slo_weights(1.0), out=self._slo_weights)
            self._slo_last_scale = 1.0

    def slo_stats(self) -> dict[str, Any]:
        """The policy in force, and averages over the steps since the last
        call (which they are reset by): for whoever drives the engine."""
        acc = self._slo_stats_acc
        steps = int(acc[0])
        out: dict[str, Any] = {"steps": steps, "policy": dict(self._slo_policy)}
        if steps > 0:
            slo_reqs = max(acc[1], 1.0)
            out.update({
                "lag_pct": float(100.0 * acc[2] / slo_reqs),
                "ahead_pct": float(100.0 * acc[3] / slo_reqs),
                "avg_budget": float(acc[4] / steps),
                # A step the plain kernel ranks loses nothing.
                "avg_loss_pct": float(100.0 * acc[5] / steps),
                "avg_scale": float(acc[6] / steps),
                "avg_load": float(acc[7] / steps),
                "sat_ema": float(self._slo_sat_ema),
            })
        acc.fill(0.0)
        return out

    def _reload_slo_policy(self) -> None:
        """Follow the policy file. It is read on the engine's critical path:
        keep it on a local disk. A file with an unknown key or a bad value is
        ignored as a whole: the policy stays the one before it."""
        assert self._slo_file is not None
        try:
            mtime = os.stat(self._slo_file).st_mtime
        except OSError:
            return
        if mtime == self._slo_file_mtime:
            return
        self._slo_file_mtime = mtime
        try:
            with open(self._slo_file) as f:
                policy = json.load(f)
            if not isinstance(policy, dict):
                raise ValueError("not a JSON object")
            self._slo_policy = resolve_slo_policy(policy, self._slo_config_policy)
        except (OSError, ValueError, TypeError) as e:
            logger.warning("Adaptive verification: SLO policy file ignored: %r", e)
            return
        logger.info("Adaptive verification: SLO policy %s", self._slo_policy)
        self._apply_slo_policy()

    def add_request(
        self, req_idx: int, slo_tpot_ms: Any = None, prefill_len: int = 0
    ) -> None:
        self._stale_confidences[self._stale_idx].np[req_idx].fill(1.0)
        self._pending_resets.append(req_idx)
        self._slo_stale_len[self._stale_idx].np[req_idx] = prefill_len
        self._confidence_probs[req_idx].fill_(1.0)
        tpot = _request_slo_tpot_ms(slo_tpot_ms)
        has_slo = tpot > 0.0
        if has_slo and not self._slo_one_rank:
            logger.warning_once(
                "Adaptive verification serves TPOT SLOs with "
                "tensor_parallel_size=1 only; the requests' SLOs are ignored."
            )
            has_slo = False
        self._slo_tpot_ms[req_idx] = tpot if has_slo else 0.0
        self._slo_start_ms[req_idx] = np.nan
        self._slo_start_len[req_idx] = prefill_len
        self._slo_target_len_np[req_idx] = np.nan
        self._slo_prev_target_np[req_idx] = np.nan
        if self._slo_last_pass is not None:
            self._slo_last_pass[req_idx] = -2
        if self._slo_last_seen_ms is not None:
            self._slo_last_seen_ms[req_idx] = np.nan
        if has_slo and not self._slo_seen:
            self._slo_seen = True
            self._apply_slo_policy()

    def _request_cycle_ms(self) -> float:
        """Expected ms between consecutive passes of the same request."""
        if self._drafter_microbatches <= 1:
            return self._slo_step_ms
        if self._slo_cycle_ms > 0.0:
            return self._slo_cycle_ms
        return self._drafter_microbatches * self._slo_step_ms

    def _update_slo_targets(self, slots: np.ndarray, decoding: np.ndarray) -> None:
        """Refresh the length each request of the step needs to be on pace.

        A request's clock starts at its first decode step, when its first
        token is out: its own prefill is not paced, as TPOT does not count it."""
        if self._slo_file is not None:
            if self._slo_step % _SLO_RELOAD_STEPS == 0:
                self._reload_slo_policy()
            self._slo_step += 1
        now = time.perf_counter() * 1e3
        if self._drafter_microbatches > 1 and self._slo_last_seen_ms is not None:
            dec_slots = slots[decoding]
            if dec_slots.size:
                prev = self._slo_last_seen_ms[dec_slots]
                gaps = now - prev[np.isfinite(prev)]
                gaps = gaps[(gaps > 0.0) & (gaps < 1e3)]
                if gaps.size:
                    obs = float(gaps.mean())
                    if self._slo_cycle_ms <= 0.0:
                        self._slo_cycle_ms = obs
                    else:
                        self._slo_cycle_ms += 0.1 * (obs - self._slo_cycle_ms)
                self._slo_last_seen_ms[dec_slots] = now
        if not self._slo_active:
            return
        tpot = self._slo_tpot_ms[slots]
        start = self._slo_start_ms[slots]
        starting = decoding & (tpot > 0.0) & np.isnan(start)
        if starting.any():
            start[starting] = now
            self._slo_start_ms[slots[starting]] = now
            self._slo_start_len[slots[starting]] += 1.0
        end = now + self._slo_policy["lead_steps"] * self._request_cycle_ms()
        with np.errstate(divide="ignore", invalid="ignore"):
            target = (end - start) / tpot + self._slo_start_len[slots]
        target[tpot <= 0.0] = np.nan
        held_to = self._slo_target_len_np[slots]
        if self._drafter_microbatches > 1 and self._slo_last_pass is not None:
            # With microbatches the lengths the CPU has are the ones the GPU
            # had when the pass before this one began. A request that ran in
            # that pass has them one pass old and is held to its target of
            # then, as without microbatches. One that sat that pass out has
            # them current: it is held to the target of this pass, which is
            # what the ranking kernel is about to compare them with. (Held to
            # its last target, a full turn old, it would look ahead of its
            # pace by the tokens of its last pass.) A step without drafts
            # is a pass too: the lengths move on with every step, so the
            # passes are counted where they are published.
            sat_out = self._slo_last_pass[slots] < self._slo_pass - 1
            held_to = np.where(sat_out & ~np.isnan(held_to), target, held_to)
            self._slo_last_pass[slots[decoding]] = self._slo_pass
        self._slo_prev_target_np[slots] = held_to
        self._slo_target_len_np[slots] = target
        async_tensor_h2d(self._slo_target_len_np, out=self._slo_target_len)

    def _discounted_scores(
        self,
        slots: np.ndarray,
        survival_probability: np.ndarray,
        valid: np.ndarray,
        max_draft_budget: int,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Scores the budget is sized on while the SLO kernel ranks the
        candidates: (expected tokens, what they count for), both in the order
        that kernel admits them. They count for less than they are expected
        to yield only while requests ahead are discounted. None when the
        plain kernel ranks."""
        policy = self._slo_policy
        # The lengths are one step old, like the confidences, so they are held
        # to the targets of that step: a request counts as lagging here if the
        # kernel saw it lagging a step ago. (Against this step's targets, the
        # tokens of the last step would all count as still missing.) A request
        # in its first decode step has no such target yet and is left out.
        produced = self._slo_stale_len[self._stale_idx].np[slots]
        need = self._slo_prev_target_np[slots] - produced
        has_slo = need == need
        n_slo = int(has_slo.sum())
        lagging = has_slo & (need > 1.0)
        max_need = policy["max_need"]
        rescuable = lagging & (need <= max_need) if max_need > 0.0 else lagging
        ahead = has_slo & (need < -policy["margin"])
        n_lag, n_ahead = int(lagging.sum()), int(ahead.sum())
        n_resc = int(rescuable.sum())
        self._slo_log += (n_slo, n_lag, n_ahead)

        # Guard: back off as the SLOs come to ask for all the pace there is
        # (the load is measured where the budget is chosen).
        sat_lo, sat_hi = policy["sat_lo"], policy["sat_hi"]
        sat_cap = (
            float(np.clip((sat_hi - self._slo_sat_ema) / (sat_hi - sat_lo), 0.0, 1.0))
            if sat_hi > sat_lo
            else 1.0
        )
        raw_scale = self._slo_ctrl_scale if policy["max_loss"] > 0.0 else 1.0
        scale = min(raw_scale, sat_cap)
        self._slo_use_slo_kernel = scale > 1e-3
        if (
            self._slo_use_slo_kernel
            and self._slo_weights is not None
            and abs(scale - self._slo_last_scale) > 0.02
        ):
            async_tensor_h2d(self._pack_slo_weights(scale), out=self._slo_weights)
            self._slo_last_scale = scale

        if max_draft_budget == 0:
            self._slo_last_eval = None
            return None

        self._slo_eval_step += 1
        do_discount = (
            policy["discount_budget"]
            and scale > 1e-3
            and n_resc >= policy["budget_gate"] * max(n_slo, 1)
        )
        # Sampled for the loss controller, or else for the statistics.
        need_loss = self._slo_eval_step % (4 if policy["max_loss"] > 0.0 else 16) == 0
        # The order matters whenever the SLO kernel ranks: a budget sized in
        # the plain order would count on candidates that kernel passes over.
        kernel_order = self._slo_use_slo_kernel
        if not kernel_order and not need_loss:
            self._slo_last_eval = (n_slo, n_lag, n_ahead, scale, None, n_resc > 0)
            return None

        # The kernel ranks with the weights it was last sent, whose scale is
        # within 0.02 of this one: the candidates are ordered with those.
        sent = self._slo_use_slo_kernel and self._slo_weights is not None
        kernel_scale = self._slo_last_scale if sent else scale
        eff_wl = 1.0 + kernel_scale * (policy["wl"] - 1.0)
        eff_wd = 1.0 - kernel_scale * (1.0 - policy["wd"])
        if policy["prefix_only"]:
            prior_expected = (
                1.0 + np.cumsum(survival_probability, axis=1) - survival_probability
            )
            pos_need = prior_expected < need[:, None]
        else:
            pos_need = True
        pos_s = survival_probability >= policy["min_s"]
        lag_pos = rescuable[:, None] & pos_need & pos_s
        ahead_pos = ahead[:, None] & (survival_probability <= policy["donor_s_min"])
        # As in the kernel: nobody to give way to, no request ahead held back.
        ahead_pos = ahead_pos & bool(np.any(lag_pos & valid))

        # Order candidates as the GPU ranking kernel does, while lagging
        # requests still count 1 toward the budget.
        rank_score = np.where(
            lag_pos,
            survival_probability * eff_wl,
            np.where(ahead_pos, survival_probability * eff_wd, survival_probability),
        )[valid]
        order = np.argsort(-rank_score)[:max_draft_budget]
        slo_expected = survival_probability[valid][order]
        self._slo_last_eval = (n_slo, n_lag, n_ahead, scale, slo_expected, n_resc > 0)
        if not kernel_order:
            return None
        if not do_discount:
            return slo_expected, slo_expected
        bwd = policy["wd"] if policy["budget_wd"] is None else policy["budget_wd"]
        eff_bwd = 1.0 - scale * (1.0 - bwd)
        weighted = np.where(
            ahead_pos, survival_probability * eff_bwd, survival_probability
        )[valid]
        return slo_expected, weighted[order]

    def batches_to_profile(self, capture_sizes: list[int]) -> Iterator[dict[str, int]]:
        """Dummy-run kwargs whose step timings seed the cost tables.

        Run these inside StepTimingCollector.collect(), then hand the block's
        timings to set_initial_cost_curves."""
        max_num_tokens = self.req_states.max_num_batched_tokens
        size = self._cudagraph_limit = capture_sizes[-1] if capture_sizes else 0
        if capture_sizes and self._cost_model is not None:
            # Decode graphs pad a step to the next captured size (and nothing
            # pads past the largest one).
            self._cost_model.graph_limit = size
            sizes = np.asarray(capture_sizes)
            tokens = np.arange(max_num_tokens + 1)
            idx = np.minimum(np.searchsorted(sizes, tokens), len(sizes) - 1)
            self._pad_lut = np.where(tokens <= size, sizes[idx], tokens)
        # Also profile beyond the capture limit: real steps run there
        # (piecewise/eager) and linear extrapolation badly underestimates
        # them. These runs double as JIT warmup for the piecewise shapes.
        tail_sizes: set[int] = set()
        if size:
            tail_sizes.add(min(size + size // 2, max_num_tokens))
            while size < max_num_tokens:
                size = min(size * 2, max_num_tokens)
                tail_sizes.add(size)
            tail_sizes -= set(capture_sizes)
        for num_tokens in capture_sizes + sorted(tail_sizes):
            for _ in range(_PROFILE_REPLAYS):
                yield {
                    "num_tokens": num_tokens,
                    "context_len": envs.VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN,
                }

    def set_initial_cost_curves(self, samples: list[StepTimingSample]) -> None:
        def median_curve(
            points: Iterable[tuple[int, float]],
        ) -> list[tuple[int, float]]:
            grouped: defaultdict[int, list[float]] = defaultdict(list)
            for key, value in points:
                grouped[key].append(value)
            return [(k, float(np.median(v))) for k, v in sorted(grouped.items())]

        # Draft curve: eager-target steps inflate drafter timings (the CPU is
        # still launching kernels, opening gaps between the drafter's events),
        # and request counts — unlike token counts — collide across execution
        # modes, so only graph-replay samples may price the draft curve.
        draft_curve = median_curve(
            (s.num_reqs, s.drafter_ms) for s in samples if s.full_cudagraph
        )
        verify_curve = median_curve(
            (s.num_target_tokens, s.forward_ms) for s in samples
        )
        self.set_cost_curves(draft_curve, verify_curve)

    def set_cost_curves(
        self,
        draft_curve: list[tuple[int, float]],
        verify_curve: list[tuple[int, float]],
    ) -> None:
        draft_curve, verify_curve = get_tp_group().broadcast_object(
            (draft_curve, verify_curve), src=0
        )
        if not draft_curve or not verify_curve:
            raise RuntimeError(
                "Adaptive verification could not profile step costs. Pass "
                "`enable_adaptive_verification=false` in the speculative config to "
                "verify a fixed number of drafts instead."
            )
        self.cost_tables = build_cost_tables_from_curves(
            draft_curve,
            verify_curve,
            self.req_states.max_num_reqs,
            self.req_states.max_num_batched_tokens,
            self._cudagraph_limit,
        )
        logger.debug("DSpark cost tables: %s", self.cost_tables)

    def update_slot_confidences(
        self, idx_mapping: torch.Tensor, confidence_probs: torch.Tensor
    ) -> None:
        """Write fresh draft confidences for `idx_mapping` on the device."""
        self._confidence_probs[idx_mapping] = confidence_probs

    def publish_confidences(self) -> None:
        """Advance the double-buffered D2H snapshot of confidences and lengths."""
        # One more step of the snapshot (see _update_slo_targets).
        self._slo_pass += 1
        ready_idx = self._stale_idx ^ 1
        with gpu_sync_allowed():
            self._copy_events[ready_idx].synchronize()
        if self._pending_resets:
            self._stale_confidences[ready_idx].np[self._pending_resets] = 1.0
            self._slo_stale_len[ready_idx].np[self._pending_resets] = (
                self.req_states.prefill_len.np[self._pending_resets]
            )
            self._pending_resets.clear()
        # Last step's copy has landed: budgets read it, this step overwrites the
        # slot they were reading before.
        self._stale_idx, write_idx = ready_idx, self._stale_idx

        write_slot = self._stale_confidences[write_idx]
        write_slot.gpu.copy_(self._confidence_probs)
        len_slot = self._slo_stale_len[write_idx] if self._slo_seen else None
        if len_slot is not None:
            len_slot.gpu.copy_(self.req_states.total_len.gpu)

        current_stream = torch.cuda.current_stream(self.req_states.device)
        self._copy_stream.wait_stream(current_stream)
        with stream(self._copy_stream, current_stream):
            write_slot.copy_to_cpu()
            if len_slot is not None:
                len_slot.copy_to_cpu()
            self._copy_events[write_idx].record()

    def record_confidences(
        self, confidence_probs: torch.Tensor, input_batch: "InputBatch"
    ) -> None:
        """Publish this step's raw confidences for the ranking kernel and start
        copying them to the CPU, where a later step's budget reads them."""
        self.update_slot_confidences(
            input_batch.idx_mapping, confidence_probs[: input_batch.num_reqs]
        )
        self.publish_confidences()

    def on_forward_start(self) -> None:
        """A step's forward pass is about to be queued: time the step that
        ends here, and hand the finished periods to the cost model."""
        if self._cost_model is None and not self._slo_seen:
            return
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        if self._open_step is not None:
            self._open_step.append(event)
            self._timed_steps.append(self._open_step)
        self._open_step = None
        if self._step_meta is not None:
            # Only steps whose budget was sized here are timed.
            self._open_step = [event, self._step_meta]
            self._step_meta = None
        while self._timed_steps and self._timed_steps[0][2].query():
            start, meta, end = self._timed_steps.popleft()
            num_reqs, num_tokens, context, prefill_tokens, expected, said = meta
            step_ms = start.elapsed_time(end)
            if said is not None and step_ms < 1e3:
                table_ms, model_ms, table_slope, model_slope = said
                self._log_err += (
                    1,
                    abs(table_ms / step_ms - 1.0),
                    abs(model_ms / step_ms - 1.0),
                    table_slope,
                    model_slope,
                )
            if step_ms < 1e3:
                self._slo_step_ms += 0.1 * (step_ms - self._slo_step_ms)
            if self._cost_model is None:
                continue
            self._count_for_rate(expected, step_ms, prefill_tokens == 0)
            self._cost_model.observe(
                num_reqs, num_tokens, context, step_ms, prefill_tokens
            )

    def _count_for_rate(self, expected: float, step_ms: float, decode: bool) -> None:
        """Add a step to the long-run rate, unless it ended in an idle engine:
        no step of a second or more, and no decode step far beyond the usual
        one (which follows a lasting change by 10% a step)."""
        if step_ms >= 1e3:
            return
        if decode:
            usual = self._rate_step_ms or step_ms
            self._rate_step_ms = usual + 0.1 * (min(step_ms, 2.0 * usual) - usual)
            if step_ms > _RATE_GAP_STEPS * usual:
                return
        self._rate_tokens = _RATE_DECAY * self._rate_tokens + expected
        self._rate_ms = _RATE_DECAY * self._rate_ms + step_ms

    def _long_run_rate(self) -> float | None:
        if not self._rate_objective or self._rate_ms < _MIN_RATE_MS:
            return None
        return self._rate_tokens / self._rate_ms

    def _padded(self, num_tokens: np.ndarray) -> np.ndarray:
        if self._pad_lut is None:
            return num_tokens
        return self._pad_lut[np.minimum(num_tokens, len(self._pad_lut) - 1)]

    def get_num_tokens(
        self,
        num_tokens_per_req: dict[str, int],
        draft_tokens: dict[str, list[int]],
    ) -> int:
        """Token count once the draft budget is trimmed to fit.

        Stashes the chosen budget in ``_batch_budget`` for the compaction and
        reallocation that follow in the same step.
        """
        assert self.cost_tables is not None
        req_ids = list(num_tokens_per_req)
        num_reqs = len(req_ids)
        scheduled_tokens = np.fromiter(
            num_tokens_per_req.values(), dtype=np.int32, count=num_reqs
        )
        scheduled_drafts = np.fromiter(
            (len(draft_tokens.get(req_id, ())) for req_id in req_ids),
            dtype=np.int32,
            count=num_reqs,
        )
        num_non_draft_tokens = scheduled_tokens - scheduled_drafts
        slots = np.fromiter(
            map(self.req_states.req_id_to_index.__getitem__, req_ids),
            dtype=np.int32,
            count=num_reqs,
        )
        stale_confidences = self._stale_confidences[self._stale_idx].np[slots]
        survival_probability = np.cumprod(stale_confidences.astype(np.float64), axis=1)
        steps = np.arange(self.num_speculative_steps)
        valid = steps[None, :] < scheduled_drafts[:, None]
        scores = np.sort(survival_probability[valid])[::-1]
        num_non_draft_tokens_total = int(num_non_draft_tokens.sum())
        max_draft_budget = min(
            int(scheduled_drafts.sum()),
            max(0, self._max_total_logits - num_reqs * self.num_bonus_tokens),
        )
        scores = scores[:max_draft_budget]
        draft_cost_ms, verify_cost_ms = self.cost_tables
        sampling = (
            self.req_states.num_computed_tokens_np[slots] + num_non_draft_tokens
            >= self.req_states.prefill_len.np[slots]
        )
        num_sampling_requests = np.count_nonzero(sampling)
        # What the budget is sized on: the expected tokens, unless requests
        # ahead of their SLO are discounted.
        counted_scores = scores
        if self._slo_seen:
            self._update_slo_targets(
                slots,
                self.req_states.num_computed_tokens_np[slots]
                >= self.req_states.prefill_len.np[slots],
            )
            plain_scores = scores
            if self._slo_active:
                discounted = self._discounted_scores(
                    slots, survival_probability, valid, max_draft_budget
                )
                if discounted is not None:
                    scores, counted_scores = discounted
        num_tokens_to_estimated_accepted_tokens = np.concatenate(
            ([num_sampling_requests], num_sampling_requests + np.cumsum(scores))
        )
        objective_tokens = num_tokens_to_estimated_accepted_tokens
        if counted_scores is not scores:
            objective_tokens = np.concatenate(
                (
                    [num_sampling_requests],
                    num_sampling_requests + np.cumsum(counted_scores),
                )
            )
        costs = (
            draft_cost_ms[len(req_ids)]
            + verify_cost_ms[
                num_non_draft_tokens_total : num_non_draft_tokens_total
                + max_draft_budget
                + 1
            ]
        )
        num_drafts_per_req = {
            req_id: int(num_drafts)
            for req_id, num_drafts in zip(req_ids, scheduled_drafts, strict=True)
        }
        num_non_draft_tokens_per_req = {
            req_id: int(num_tokens)
            for req_id, num_tokens in zip(req_ids, num_non_draft_tokens, strict=True)
        }
        model = self._cost_model
        rate = None
        if model is not None:
            # Every decoding request brings one token that is no draft.
            prefill_tokens = num_non_draft_tokens_total - num_reqs
            context = int(self.req_states.num_computed_tokens_np[slots].sum())
            num_tokens = self._padded(
                num_non_draft_tokens_total + np.arange(max_draft_budget + 1)
            )
            rate = self._long_run_rate() if model.ready else None
            table_costs = costs
            # The step's own ratio needs its absolute cost, which the model
            # knows for prefill-mixed steps only after seeing some; the rate
            # objective needs just the cost of the extra tokens, which it takes
            # from decode steps until then.
            if model.ready and (
                prefill_tokens == 0 or model.prices_mixed or rate is not None
            ):
                costs = model.step_cost(
                    num_reqs,
                    num_tokens,
                    context,
                    prefill_tokens if model.prices_mixed else 0,
                )
        if rate is None:
            draft_budget = int(np.argmax(objective_tokens / costs))
        else:
            draft_budget = int(np.argmax(objective_tokens - rate * costs))
        if self._slo_active:
            # The guard's load: the pace the SLOs ask of this step over the
            # pace it is expected to deliver.
            tpot = self._slo_tpot_ms[slots]
            paced = sampling & (tpot > 0.0)
            if paced.any():
                asked = float((self._request_cycle_ms() / tpot[paced]).mean())
                given = float(
                    num_tokens_to_estimated_accepted_tokens[draft_budget]
                ) / max(num_sampling_requests, 1)
                load = asked / max(given, 1e-6)
                if self._slo_sat_ema == 0.0:
                    self._slo_sat_ema = load
                else:
                    self._slo_sat_ema += 0.01 * (load - self._slo_sat_ema)
        if self._slo_active and self._slo_last_eval is not None:
            n_slo, n_lag, n_ahead, scale, slo_expected, has_resc = self._slo_last_eval
            self._slo_last_eval = None
            step_loss = 0.0
            if slo_expected is not None:
                # Against the step the plain rule would run: its own budget,
                # its own order. So a budget the discount shortened counts too.
                plain_tokens = np.concatenate(
                    (
                        [num_sampling_requests],
                        num_sampling_requests + np.cumsum(plain_scores),
                    )
                )
                if rate is None:
                    plain_budget = int(np.argmax(plain_tokens / costs))
                else:
                    plain_budget = int(np.argmax(plain_tokens - rate * costs))
                plain_rate = plain_tokens[plain_budget] / costs[plain_budget]
                slo_rate = (
                    num_tokens_to_estimated_accepted_tokens[draft_budget]
                    / costs[draft_budget]
                )
                step_loss = max(0.0, 1.0 - float(slo_rate / plain_rate))
                p = self._slo_policy
                max_loss = p["max_loss"]
                if max_loss > 0.0:
                    ctrl = self._slo_ctrl_scale
                    if step_loss > max_loss:
                        # Where a loss in proportion to the scale would meet
                        # the cap; one bad step does not switch the rule off.
                        ctrl *= max(0.5, max_loss / step_loss)
                    elif has_resc and scale >= ctrl - 1e-3:
                        ctrl += p["adapt_lr"] * (1.0 - step_loss / max_loss)
                    self._slo_ctrl_scale = float(np.clip(ctrl, 0.0, 1.0))
            load = self._slo_sat_ema
            self._slo_stats_acc += (
                1.0, n_slo, n_lag, n_ahead,
                draft_budget, step_loss, scale, load,
            )
            self._slo_log_ctrl += (1.0, scale, load, step_loss)
        if model is None and self._slo_seen:
            # Timed for the step period the SLO targets look ahead by.
            self._step_meta = (num_reqs, 0, 0, 0, 0.0, None)
        if model is not None:
            said = None
            if self._log_interval and model.ready and prefill_tokens == 0:
                # For the log: what both said of this step, and of the cost of
                # one more token (over the next 32). `costs` is the model's.
                more = min(draft_budget + 32, max_draft_budget)
                span = max(int(num_tokens[more] - num_tokens[draft_budget]), 1)
                said = (
                    float(table_costs[draft_budget]),
                    float(costs[draft_budget]),
                    float(table_costs[more] - table_costs[draft_budget]) / span,
                    float(costs[more] - costs[draft_budget]) / span,
                )
            self._step_meta = (
                num_reqs,
                int(num_tokens[draft_budget]),
                context,
                prefill_tokens,
                float(num_tokens_to_estimated_accepted_tokens[draft_budget]),
                said,
            )
            self._log_step(num_reqs, draft_budget, max_draft_budget, costs)
        self._batch_budget = (
            num_drafts_per_req,
            num_non_draft_tokens_per_req,
            draft_budget,
        )
        return sum(num_non_draft_tokens_per_req.values()) + draft_budget

    def _log_step(
        self, num_reqs: int, budget: int, max_budget: int, costs: np.ndarray
    ) -> None:
        if not self._log_interval:
            return
        acc = self._log_acc
        acc += (1, num_reqs, budget, max_budget, costs[budget], costs[0])
        if acc[0] < self._log_interval:
            return
        model = self._cost_model
        assert model is not None
        logger.info(
            "Adaptive verification: steps=%d reqs=%.1f drafts/req=%.2f of %.2f "
            "cost=%.2fms (no drafts: %.2fms) rate=%.3f tok/ms; cost model: "
            "samples=%d (%d with prefill) ready=%s rel_err=%.3f theta=%s; period "
            "error over %d decode steps: tables %.1f%% model %.1f%%; ms per "
            "extra token: tables %.4f model %.4f; SLO requests per step %.1f, "
            "lagging %.2f, ahead %.2f; SLO rule strength %.2f, load %.2f, "
            "expected-token loss %.2f%%",
            int(acc[0]),
            acc[1] / acc[0],
            acc[2] / max(acc[1], 1.0),
            acc[3] / max(acc[1], 1.0),
            acc[4] / acc[0],
            acc[5] / acc[0],
            self._rate_tokens / max(self._rate_ms, 1e-9),
            model.num_samples,
            model.num_mixed_samples,
            model.ready,
            model.rel_err,
            None if model.theta is None else np.round(model.theta, 3).tolist(),
            int(self._log_err[0]),
            *(self._log_err[1:] / max(self._log_err[0], 1.0) * (100, 100, 1, 1)),
            self._slo_log[0] / acc[0],
            self._slo_log[1] / max(self._slo_log[0], 1.0),
            self._slo_log[2] / max(self._slo_log[0], 1.0),
            *(self._slo_log_ctrl[1:] / max(self._slo_log_ctrl[0], 1.0) * (1, 1, 100)),
        )
        acc.fill(0.0)
        self._log_err.fill(0.0)
        self._slo_log.fill(0.0)
        self._slo_log_ctrl.fill(0.0)

    def compact_batch(
        self,
        num_draft_tokens_per_req: np.ndarray,
        num_scheduled_tokens: np.ndarray,
        cu_num_logits_np: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compact the CPU batch to the chosen draft budget.

        Returns the compacted per-request token counts and the CPU cu_num_logits_np.
        If the draft budget is 0, we can know cu_num_logits_np exactly, otherwise
        its unchanged/an-upper-bound.
        """
        batch_budget = self._batch_budget
        assert batch_budget is not None
        _, _, draft_budget = batch_budget
        num_drafts = int(num_draft_tokens_per_req.sum())
        if draft_budget == num_drafts:
            return num_scheduled_tokens, cu_num_logits_np

        num_non_draft_tokens = num_scheduled_tokens - num_draft_tokens_per_req
        if draft_budget == 0:
            # The draft budget is 0, so we can know cu_num_logits_np exactly. This helps
            # when we would exceed the sampler logit chunk size.
            num_reqs = num_scheduled_tokens.shape[0]
            cu_num_logits_np = (
                np.arange(num_reqs + 1, dtype=cu_num_logits_np.dtype)
                * self.num_bonus_tokens
            )
            return num_non_draft_tokens, cu_num_logits_np

        is_verification_request = num_draft_tokens_per_req > 0
        num_verification_reqs = int(is_verification_request.sum())
        # sort_batch_req_ids keeps verification requests at the front.
        assert np.all(is_verification_request[:num_verification_reqs])
        # for the CPU side buffer we distribute draft tokens evenly
        draft_lens_cpu = np.zeros_like(num_non_draft_tokens)
        draft_lens_cpu[:num_verification_reqs] = draft_budget // num_verification_reqs
        draft_lens_cpu[: draft_budget % num_verification_reqs] += 1
        return num_non_draft_tokens + draft_lens_cpu, cu_num_logits_np

    def reallocate_drafts(
        self, req_ids: list[str], idx_mapping: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        batch_budget, self._batch_budget = self._batch_budget, None
        assert batch_budget is not None
        num_drafts_per_req, num_non_draft_tokens_per_req, draft_budget = batch_budget
        num_reqs = idx_mapping.shape[0]
        scheduled_drafts = np.fromiter(
            (num_drafts_per_req[req_id] for req_id in req_ids),
            dtype=np.int32,
            count=num_reqs,
        )
        num_non_draft_tokens = np.fromiter(
            (num_non_draft_tokens_per_req[req_id] for req_id in req_ids),
            dtype=np.int32,
            count=num_reqs,
        )
        num_tokens = int(num_non_draft_tokens.sum()) + draft_budget

        # Rank draft slots by survival probability and admit the best prefix.
        # capacities enters holding each request's valid draft count (the kernel
        # uses it to bound eligible slots) and leaves holding the admitted count.
        capacities = self._batch_draft_capacity[:num_reqs]
        if draft_budget == 0:
            capacities.zero_()
        else:
            async_tensor_h2d(scheduled_drafts, out=capacities)
            if draft_budget < int(scheduled_drafts.sum()):
                if self._slo_active and self._slo_use_slo_kernel:
                    _assign_draft_token_budget_slo_compiled(
                        self._confidence_probs,
                        idx_mapping,
                        capacities,
                        draft_budget,
                        self.num_speculative_steps,
                        self._slo_target_len,
                        self.req_states.total_len.gpu,
                        self._slo_weights,
                    )
                else:
                    _assign_draft_token_budget_compiled(
                        self._confidence_probs,
                        idx_mapping,
                        capacities,
                        draft_budget,
                        self.num_speculative_steps,
                    )

        num_non_draft_tokens_gpu = self._num_non_draft_tokens[:num_reqs]
        async_tensor_h2d(num_non_draft_tokens, out=num_non_draft_tokens_gpu)
        self._cu_num_logits[:1].zero_()
        torch.cumsum(
            capacities + self.num_bonus_tokens,
            dim=0,
            out=self._cu_num_logits[1 : num_reqs + 1],
        )
        self.query_start_loc[:1].zero_()
        torch.cumsum(
            capacities + num_non_draft_tokens_gpu,
            dim=0,
            out=self.query_start_loc[1 : num_reqs + 1],
        )
        self.query_start_loc[num_reqs + 1 :].fill_(num_tokens)
        return (
            self._cu_num_logits[: num_reqs + 1],
            self.query_start_loc,
            draft_budget,
        )


def maybe_create_adaptive_verification_manager(
    *,
    enable_adaptive_verification: bool,
    attn_groups: list[list["AttentionGroup"]],
    req_states: "RequestState",
    query_start_loc: torch.Tensor,
    num_bonus_tokens: int,
    max_total_logits: int,
    vllm_config: "VllmConfig",
    target_layer_names: set[str] | None = None,
    additional_attn_cg_support: tuple[AttentionCGSupport, str | None] | None = None,
    cost_model: str = "profile",
    objective: str = "step",
    slo_policy: dict[str, Any] | None = None,
    drafter_microbatches: int = 1,
) -> AdaptiveVerificationManager | None:
    if not enable_adaptive_verification:
        return None

    # The selector rejects unsupported backends, but models that
    # hard-wire theirs (e.g. DeepSeek-V4) never go through it.
    backend = get_query_lens_mismatch_unsupported_backend(
        attn_groups, checked_layer_names=target_layer_names
    )
    if backend is not None:
        raise ValueError(
            "Adaptive verification trims verification requests on device, which"
            f" the {backend} attention backend does not support. Pass "
            "enable_adaptive_verification=false in the speculative config, or "
            "use a backend that does."
        )

    # The runner's decode_query_len, the width varlen decode graphs capture.
    max_query_len = req_states.num_speculative_steps + num_bonus_tokens
    unsupported: tuple[str | None, int | None] | None = (
        get_varlen_cudagraph_unsupported_backend(
            attn_groups,
            vllm_config,
            max_query_len,
            checked_layer_names=target_layer_names,
        )
    )
    if unsupported is None and additional_attn_cg_support is not None:
        # Groups built outside init_attn_backend report only their support
        # level, and without a bound only ALWAYS replays varlen batches.
        additional_support, additional_backend = additional_attn_cg_support
        if additional_support != AttentionCGSupport.ALWAYS:
            unsupported = additional_backend, None
    if unsupported is not None:
        backend, bound = unsupported
        allowed = "none" if bound is None else f"at most {bound}"
        raise ValueError(
            "Adaptive verification replays decode cudagraphs whose per-request "
            f"query lengths vary up to {max_query_len}, but {backend} allows "
            f"{allowed}. Pass enable_adaptive_verification=false in the "
            "speculative config, or use a backend that does."
        )

    return AdaptiveVerificationManager(
        req_states,
        query_start_loc,
        num_bonus_tokens,
        max_total_logits=max_total_logits,
        cost_model=cost_model,
        objective=objective,
        slo_policy=slo_policy,
        drafter_microbatches=drafter_microbatches,
    )
