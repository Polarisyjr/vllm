# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Online step-cost model of adaptive verification."""

import numpy as np

from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
    AdaptiveVerificationManager,
    OnlineStepCostModel,
)


def true_cost(num_reqs, num_tokens, context):
    """Synthetic step: flat below 96 tokens, then 0.02 ms/token."""
    base = 6.0 + 0.02 * num_reqs + 4e-5 * context
    verify = 0.004 * np.minimum(num_tokens, 96) + 0.02 * np.maximum(num_tokens - 96, 0)
    return base + verify


def feed(model, rng, num_reqs_choices, num_samples=3000, max_drafts=7):
    for _ in range(num_samples):
        num_reqs = int(rng.choice(num_reqs_choices))
        num_tokens = num_reqs + int(rng.integers(0, num_reqs * max_drafts + 1))
        context = num_reqs * int(rng.integers(500, 3000))
        cost = true_cost(num_reqs, num_tokens, context)
        model.observe(num_reqs, num_tokens, context, cost * rng.normal(1.0, 0.01))


def test_model_recovers_what_one_more_token_costs():
    rng = np.random.default_rng(0)
    model = OnlineStepCostModel()
    assert not model.ready
    feed(model, rng, [16, 64, 128])
    assert model.ready

    for num_reqs in (16, 64, 128):
        context = num_reqs * 1500
        tokens = num_reqs + np.arange(num_reqs * 7 + 1)
        predicted = model.step_cost(num_reqs, tokens, context)
        actual = true_cost(num_reqs, tokens, context)
        assert np.max(np.abs(predicted / actual - 1.0)) < 0.03
        if num_reqs >= 64:
            # The slope past the flat part, which is what sizes the budget.
            slope = (predicted[-1] - predicted[-65]) / 64
            assert abs(slope / 0.02 - 1.0) < 0.1


def test_requests_and_context_are_priced_apart_from_tokens():
    rng = np.random.default_rng(1)
    model = OnlineStepCostModel()
    feed(model, rng, [16, 64, 128])
    tokens = np.array([256])
    few, many = (model.step_cost(n, tokens, 64 * 1500)[0] for n in (32, 128))
    assert abs((many - few) - 0.02 * 96) < 0.2
    short, long = (model.step_cost(64, tokens, 64 * c)[0] for c in (500, 3000))
    assert abs((long - short) - 4e-5 * 64 * 2500) < 0.5


def test_predicted_cost_never_decreases_with_the_budget():
    rng = np.random.default_rng(2)
    model = OnlineStepCostModel()
    for _ in range(400):
        # Noise only: the fit may come out with a negative token slope.
        model.observe(16, 16 + int(rng.integers(0, 48)), 16000, rng.normal(8, 1))
    cost = model.step_cost(16, 16 + np.arange(49), 16000)
    assert np.all(np.diff(cost) >= 0) and cost[0] > 0


def test_a_few_stalled_steps_do_not_move_the_fit():
    rng = np.random.default_rng(3)
    model = OnlineStepCostModel()
    for i in range(3000):
        num_tokens = 64 + int(rng.integers(0, 64 * 7 + 1))
        cost = true_cost(64, num_tokens, 64 * 1500)
        if i % 100 == 0:
            cost += 2000.0  # the engine sat idle before its next step
        model.observe(64, num_tokens, 64 * 1500, cost * rng.normal(1.0, 0.01))
    tokens = 64 + np.arange(64 * 7 + 1)
    predicted = model.step_cost(64, tokens, 64 * 1500)
    assert np.max(np.abs(predicted / true_cost(64, tokens, 64 * 1500) - 1.0)) < 0.05


def test_prefill_mixed_steps_get_their_own_cost():
    rng = np.random.default_rng(4)
    model = OnlineStepCostModel()
    feed(model, rng, [16, 64])
    assert not model.prices_mixed
    for _ in range(1500):
        num_reqs = int(rng.choice([16, 64]))
        prefill = int(rng.integers(100, 2000))
        num_tokens = num_reqs + prefill + int(rng.integers(0, num_reqs * 7 + 1))
        cost = true_cost(num_reqs, num_tokens, num_reqs * 1500) + 3.0 + 0.01 * prefill
        model.observe(num_reqs, num_tokens, num_reqs * 1500, cost, prefill)
    assert model.prices_mixed
    tokens = 64 + 1000 + np.arange(64 * 7 + 1)
    predicted = model.step_cost(64, tokens, 64 * 1500, 1000)
    actual = true_cost(64, tokens, 64 * 1500) + 3.0 + 10.0
    assert np.max(np.abs(predicted / actual - 1.0)) < 0.05
    # Pure-decode steps keep their fit.
    tokens = 64 + np.arange(64 * 7 + 1)
    predicted = model.step_cost(64, tokens, 64 * 1500)
    assert np.max(np.abs(predicted / true_cost(64, tokens, 64 * 1500) - 1.0)) < 0.05


def test_cost_jump_past_the_cudagraph_limit_is_learned():
    rng = np.random.default_rng(5)
    model = OnlineStepCostModel()
    model.graph_limit = 512
    for _ in range(4000):
        num_tokens = 64 + int(rng.integers(0, 64 * 8 + 1))
        cost = true_cost(64, num_tokens, 64 * 400) + (4.0 if num_tokens > 512 else 0.0)
        model.observe(64, num_tokens, 64 * 400, cost * rng.normal(1.0, 0.01))
    tokens = np.array([500, 512, 513, 560])
    predicted = model.step_cost(64, tokens, 64 * 400)
    assert predicted[2] - predicted[1] > 3.0
    assert predicted[1] - predicted[0] < 1.0


def test_candidate_budgets_are_priced_at_the_captured_graph_size():
    manager = AdaptiveVerificationManager.__new__(AdaptiveVerificationManager)
    manager._pad_lut = None
    tokens = np.array([3, 9, 520])
    np.testing.assert_array_equal(manager._padded(tokens), tokens)
    # Captured sizes 1, 2, 4, 8, 16: a step pads up to the next one, and past
    # the largest nothing pads.
    sizes = np.array([1, 2, 4, 8, 16])
    count = np.arange(33)
    idx = np.minimum(np.searchsorted(sizes, count), len(sizes) - 1)
    manager._pad_lut = np.where(count <= 16, sizes[idx], count)
    np.testing.assert_array_equal(
        manager._padded(np.array([3, 4, 9, 16, 17])), [4, 4, 16, 16, 17]
    )


def test_prefill_mixed_steps_are_priced_once_the_fit_has_seen_them():
    rng = np.random.default_rng(6)
    model = OnlineStepCostModel()
    feed(model, rng, [16, 64], num_samples=300)
    assert model.ready
    theta = model.theta
    for _ in range(32):
        # Counted, but not in the fit yet.
        assert not model.prices_mixed and model.theta is theta
        cost = true_cost(64, 64 + 500 + 100, 64 * 1500) + 3.0 + 5.0
        model.observe(64, 64 + 500 + 100, 64 * 1500, cost, 500)
    # Enough of them: fitted at once, not at the next periodic refit.
    assert model.prices_mixed and model.theta is not theta


def test_rate_ignores_the_gap_an_idle_engine_leaves():
    manager = AdaptiveVerificationManager.__new__(AdaptiveVerificationManager)
    manager._rate_tokens = manager._rate_ms = manager._rate_step_ms = 0.0

    def rate():
        return manager._rate_tokens / manager._rate_ms

    for _ in range(100):
        manager._count_for_rate(200.0, 10.0, True)
    busy = rate()
    assert abs(busy - 20.0) < 1e-9
    # Half a second of idle engine after a decode step, then five.
    manager._count_for_rate(200.0, 500.0, True)
    manager._count_for_rate(200.0, 5000.0, True)
    assert rate() == busy
    # A step that prefills may take that long.
    manager._count_for_rate(200.0, 500.0, False)
    assert rate() < busy
    # A lasting change of the period is followed after a few steps.
    slower = rate()
    for _ in range(40):
        manager._count_for_rate(200.0, 150.0, True)
    assert manager._rate_step_ms > 100.0 and rate() < slower
