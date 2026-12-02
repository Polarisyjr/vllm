# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SLO-aware allocation of adaptive verification."""

import json
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.v1.worker.gpu.spec_decode import adaptive_verification
from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
    SLO_POLICY_DEFAULTS,
    AdaptiveVerificationManager,
    _assign_draft_token_budget,
    _assign_draft_token_budget_slo,
    resolve_slo_policy,
)

NAN = float("nan")


# wl, wd and margin, and the optional controls off.
WEIGHTS = (2.0, 0.5, 10.0, 0.0, 0.0, 0.0, 1.0)


def admitted(confidences, need, budget, weights=WEIGHTS):
    """Drafts each request gets verified; `need` = tokens it must commit to be
    on pace (NaN: no SLO)."""
    num_reqs, num_steps = len(confidences), len(confidences[0])
    capacities = torch.full((num_reqs,), num_steps, dtype=torch.int32)
    _assign_draft_token_budget_slo(
        torch.tensor(confidences, dtype=torch.float32),
        torch.arange(num_reqs),
        capacities,
        budget,
        num_steps,
        torch.tensor(need, dtype=torch.float32),
        torch.zeros(num_reqs, dtype=torch.int32),
        torch.tensor(weights, dtype=torch.float32),
    )
    return capacities.tolist()


def test_requests_without_slo_are_ranked_as_before():
    rng = np.random.default_rng(0)
    confidences = rng.uniform(0.3, 0.95, size=(6, 5)).tolist()
    for budget in (4, 11, 23):
        expected = torch.full((6,), 5, dtype=torch.int32)
        _assign_draft_token_budget(
            torch.tensor(confidences, dtype=torch.float32),
            torch.arange(6),
            expected,
            budget,
            5,
        )
        assert admitted(confidences, [NAN] * 6, budget) == expected.tolist()
        # On pace is neither behind nor ahead.
        assert admitted(confidences, [0.0] * 6, budget) == expected.tolist()


def test_a_lagging_request_takes_slots_from_a_better_draft():
    confidences = [[0.7] * 4, [0.6] * 4]
    assert admitted(confidences, [NAN, NAN], 3) == [2, 1]
    # The second request needs three tokens to be back on pace.
    assert admitted(confidences, [0.0, 3.0], 3) == [1, 2]
    # The token every step guarantees is enough: not lagging.
    assert admitted(confidences, [0.0, 1.0], 3) == [2, 1]


def test_a_request_ahead_of_its_slo_gives_slots_up_while_another_lags():
    confidences = [[0.7] * 4, [0.6] * 4, [0.2] * 4]
    # On pace, on pace, lagging.
    assert admitted(confidences, [0.0, 0.0, 3.0], 4) == [2, 1, 1]
    # The first is ahead: it gives a slot up, to whoever ranks next.
    assert admitted(confidences, [-20.0, 0.0, 3.0], 4) == [1, 2, 1]
    # Ahead, but by less than the margin.
    assert admitted(confidences, [-5.0, 0.0, 3.0], 4) == [2, 1, 1]
    # Nobody lags: nobody is held back.
    assert admitted(confidences, [-20.0, 0.0, 0.0], 4) == [2, 2, 0]
    # Nor when the lagging request has no draft to take a slot with.
    capacities = torch.tensor([4, 4, 0], dtype=torch.int32)
    _assign_draft_token_budget_slo(
        torch.tensor(confidences, dtype=torch.float32),
        torch.arange(3),
        capacities,
        4,
        4,
        torch.tensor([-20.0, 0.0, 3.0]),
        torch.zeros(3, dtype=torch.int32),
        torch.tensor(WEIGHTS),
    )
    assert capacities.tolist() == [2, 2, 0]


def test_the_budget_is_spent_whoever_gets_it():
    rng = np.random.default_rng(1)
    confidences = rng.uniform(0.3, 0.95, size=(8, 7)).tolist()
    need = [3.0, -30.0, 0.0, NAN, 5.0, -15.0, 1.5, NAN]
    for budget in (1, 9, 30, 55):
        assert sum(admitted(confidences, need, budget)) == budget


def test_policy_defaults_overrides_and_checks():
    assert resolve_slo_policy(None) == SLO_POLICY_DEFAULTS
    policy = resolve_slo_policy({"wl": 4, "discount_budget": False})
    assert policy["wl"] == 4.0 and not policy["discount_budget"]
    assert policy["wd"] == SLO_POLICY_DEFAULTS["wd"]
    # A later policy starts from the one it is given, not from the defaults.
    assert resolve_slo_policy({"margin": 20}, policy)["wl"] == 4.0
    with pytest.raises(ValueError, match="Unknown"):
        resolve_slo_policy({"mode": "weight"})
    with pytest.raises(ValueError, match="wd in"):
        resolve_slo_policy({"wd": 2.0})
    with pytest.raises(ValueError, match="true or false"):
        resolve_slo_policy({"enabled": 1})


def make_manager(need: np.ndarray, policy: dict) -> AdaptiveVerificationManager:
    """Eight requests with four drafts of confidence 0.8 each; a step costs
    2 ms and 0.1 ms per token."""
    num_reqs, num_steps = len(need), 4
    manager = AdaptiveVerificationManager.__new__(AdaptiveVerificationManager)
    manager.num_speculative_steps = num_steps
    manager._stale_confidences = [
        SimpleNamespace(np=np.full((num_reqs, num_steps), 0.8))
    ]
    manager._stale_idx = 0
    manager.req_states = SimpleNamespace(
        req_id_to_index={f"r{i}": i for i in range(num_reqs)},
        num_computed_tokens_np=np.ones(num_reqs, dtype=np.int32),
        prefill_len=SimpleNamespace(np=np.ones(num_reqs, dtype=np.int32)),
    )
    manager.cost_tables = (np.zeros(num_reqs + 1), 2.0 + 0.1 * np.arange(64))
    manager._max_total_logits = 1 << 30
    manager.num_bonus_tokens = 1
    manager._slo_seen = True
    manager._slo_policy = resolve_slo_policy(policy)
    manager._slo_active = manager._slo_policy["enabled"]
    manager._slo_file = None
    manager._slo_target_len_np = need.astype(np.float32)
    # The budget holds the stale lengths (zeros here) to the last step's targets.
    manager._slo_prev_target_np = manager._slo_target_len_np
    manager._slo_stale_len = [SimpleNamespace(np=np.zeros(num_reqs, dtype=np.int32))]
    manager._slo_log = np.zeros(3)
    manager._slo_log_ctrl = np.zeros(4)
    # An SLO of 8 ms a token and steps of 10 ms: 1.25 tokens a step.
    manager._slo_tpot_ms = np.where(np.isnan(need), 0.0, 8.0)
    manager._slo_step_ms = 10.0
    manager._slo_sat_ema = 0.0
    manager._slo_ctrl_scale = 1.0
    manager._slo_last_scale = -1.0
    manager._slo_use_slo_kernel = manager._slo_active
    manager._slo_eval_step = 0
    manager._slo_last_eval = None
    manager._slo_stats_acc = np.zeros(8)
    # No device to send the kernel's weights to.
    manager._slo_weights = None
    manager._update_slo_targets = lambda slots, sampling: None
    return manager


def budget(manager: AdaptiveVerificationManager) -> int:
    req_ids = list(manager.req_states.req_id_to_index)
    k = manager.num_speculative_steps
    num_tokens = manager.get_num_tokens(
        dict.fromkeys(req_ids, 1 + k), dict.fromkeys(req_ids, [0] * k)
    )
    return num_tokens - len(req_ids)


def test_budget_shrinks_when_requests_ahead_are_discounted():
    # Four requests behind their SLO, four well ahead of it.
    need = np.array([3.0] * 4 + [-20.0] * 4)
    plain = budget(make_manager(need, {"enabled": False}))
    # Every draft token is worth verifying on its own merits up to the third.
    assert plain == 24
    # Ranked by their SLOs, the lagging requests' four drafts all come before
    # the first of a request ahead, and the budget is sized in that order:
    # the step that pays best then reaches the third draft of those ahead.
    ranked = budget(make_manager(need, {"discount_budget": False}))
    assert ranked == 28
    # Discounted, the requests ahead keep one draft each.
    assert budget(make_manager(need, {})) == 20
    assert budget(make_manager(need, {"budget_wd": 0.25})) == 16
    # The discount waits until enough requests are behind.
    assert budget(make_manager(need, {"budget_gate": 0.6})) == ranked
    # No request ahead: nothing to discount.
    assert budget(make_manager(np.array([3.0] * 8), {})) == plain
    # No request behind: those ahead are neither held back nor discounted.
    assert budget(make_manager(np.array([0.0] * 4 + [-20.0] * 4), {})) == plain
    # Policy off, or requests without an SLO: sized as before.
    assert budget(make_manager(need, {"enabled": False})) == plain
    assert budget(make_manager(np.full(8, np.nan), {})) == plain


def test_budget_is_sized_in_the_order_the_kernel_admits():
    # Two lagging requests with poor drafts, two on pace with good ones.
    manager = make_manager(np.array([3.0, 3.0, 0.0, 0.0]), {})
    survival = np.cumprod(np.array([[0.5] * 4] * 2 + [[0.9] * 4] * 2), axis=1)
    valid = np.ones_like(survival, dtype=bool)
    expected, counted = manager._discounted_scores(np.arange(4), survival, valid, 16)
    # wl = 2 ranks the lagging requests' first drafts (2 x 0.5) above 0.9 ...
    assert expected[:4].tolist() == [0.5, 0.5, 0.9, 0.9]
    # ... and they count for the tokens they are expected to yield, not twice.
    assert counted[:4].tolist() == [0.5, 0.5, 0.9, 0.9]


def test_rate_prices_prefill_steps_the_fit_has_not_seen_as_decode_steps():
    class Model:
        ready = True
        prices_mixed = False

        def step_cost(self, num_reqs, num_tokens, context, prefill_tokens=0):
            self.prefill_tokens = prefill_tokens
            return 2.0 + 0.1 * np.arange(len(num_tokens))

    manager = make_manager(np.full(8, np.nan), {})
    model = manager._cost_model = Model()
    req_ids = list(manager.req_states.req_id_to_index)
    k = manager.num_speculative_steps
    # Seven requests decode; the first one prefills 21 tokens.
    num_tokens = dict.fromkeys(req_ids, 1 + k) | {"r0": 21}
    drafts = dict.fromkeys(req_ids[1:], [0] * k)

    # The step's own ratio: the startup tables until the fit prices such steps.
    manager.get_num_tokens(num_tokens, drafts)
    assert not hasattr(model, "prefill_tokens")
    # The rate needs only the cost of the extra tokens: a decode step's.
    manager._rate_objective = True
    manager._rate_tokens = manager._rate_ms = 1000.0
    manager.get_num_tokens(num_tokens, drafts)
    assert model.prefill_tokens == 0
    model.prices_mixed = True
    manager.get_num_tokens(num_tokens, drafts)
    assert model.prefill_tokens == 20


def test_prefix_only_limits_boost_to_deficit_prefix():
    # Req 0 needs 2.2 tokens; its first draft (0.8) brings expected to 1.8 < 2.2,
    # its second (0.64) brings expected to 2.44 >= 2.2, so drafts 2..3 are NOT boosted.
    confidences = [[0.8, 0.8, 0.8, 0.8], [0.75, 0.75, 0.75, 0.75]]
    # Full boost (prefix_only=0): req 0 takes all 4 drafts.
    w_full = (2.0, 0.5, 10.0, 0.0, 0.0, 0.0, 1.0)
    assert admitted(confidences, [2.2, 0.0], 4, weights=w_full) == [4, 0]
    # Prefix-only (prefix_only=1): req 0 boosts only drafts 0..1; req 1 wins draft 0.
    w_pref = (2.0, 0.5, 10.0, 1.0, 0.0, 0.0, 1.0)
    assert admitted(confidences, [2.2, 0.0], 4, weights=w_pref) == [2, 2]


def test_donor_s_min_protects_high_probability_ahead_tokens():
    # Req 0 is ahead with high survival [0.9, 0.81, 0.729, 0.6561];
    # Req 1 is on pace with survival [0.6, 0.36, 0.216, 0.1296];
    # Req 2 lags (so that req 0 gives way at all) with drafts too poor to win.
    confidences = [[0.9] * 4, [0.6] * 4, [0.1] * 4]
    need = [-20.0, 0.0, 3.0]
    # Without donor_s_min (1.0): all of req 0 discounted by 0.5 -> req 1 steals slot 0.
    w_all = (2.0, 0.5, 10.0, 0.0, 0.0, 0.0, 1.0)
    assert admitted(confidences, need, 3, weights=w_all) == [2, 1, 0]
    # With donor_s_min=0.65: all 4 of req 0 have survival > 0.65 -> fully protected!
    w_prot = (2.0, 0.5, 10.0, 0.0, 0.0, 0.0, 0.65)
    assert admitted(confidences, need, 3, weights=w_prot) == [3, 0, 0]


def test_min_s_and_max_need_guardrails():
    # Hopeless request (need=30 > max_need=20) should not steal from better draft.
    confidences = [[0.8] * 4, [0.4] * 4]
    w_guard = (3.0, 0.5, 10.0, 0.0, 20.0, 0.15, 1.0)
    assert admitted(confidences, [0.0, 30.0], 2, weights=w_guard) == [2, 0]
    # Rescuable request (need=5 <= 20), but survival 0.1 < min_s=0.15 is not boosted.
    confidences_low = [[0.5] * 4, [0.1] * 4]
    assert admitted(confidences_low, [0.0, 5.0], 2, weights=w_guard) == [2, 0]


def test_loss_controller_scales_the_rule_down_without_switching_it_off():
    # Two lagging requests with weak drafts, six ahead with strong ones: at
    # full strength the rule gives up far more than max_loss. With drafts this
    # uniform the loss is all or nothing in the scale, so no scale sits at the
    # cap: the controller has to move around the strength where the loss sets in.
    need = np.array([4.0, 4.0] + [-20.0] * 6)
    mgr = make_manager(need, {"wl": 3.0, "wd": 0.4, "max_loss": 0.005, "adapt_lr": 0.2})
    confidences = np.array([[0.35] * 4] * 2 + [[0.9] * 4] * 6, dtype=np.float32)
    mgr._stale_confidences = [SimpleNamespace(np=confidences)]
    mgr._slo_ctrl_scale = 1.0
    scales = []
    for _ in range(40):
        budget(mgr)
        scales.append(mgr._slo_ctrl_scale)
    # One step over the cap halves the scale at most ...
    assert scales[0] == 0.5
    # ... and it settles in a band: not back at full strength, never off.
    assert 0.1 < min(scales[8:]) and max(scales[8:]) < 0.6
    assert mgr._slo_use_slo_kernel


def test_stale_lengths_are_held_to_the_targets_of_their_step():
    # This step's targets ask four requests for three tokens. The lengths the
    # budget sees are a step old, and a step ago those requests were on pace:
    # they do not count as lagging, and nothing is discounted.
    need = np.array([3.0] * 4 + [-20.0] * 4)
    plain = budget(make_manager(need, {"enabled": False}))
    manager = make_manager(need, {})
    manager._slo_prev_target_np = np.array([0.0] * 4 + [-20.0] * 4, dtype=np.float32)
    assert budget(manager) == plain
    assert manager._slo_log.tolist() == [8, 0, 4]
    # A request in its first decode step had no target a step ago: not judged.
    manager = make_manager(need, {})
    manager._slo_prev_target_np = np.full(8, np.nan, dtype=np.float32)
    assert budget(manager) == plain
    assert manager._slo_log.tolist() == [0, 0, 0]


def test_guard_backs_off_as_the_slos_ask_for_all_the_pace_there_is():
    need = np.array([3.0] * 4 + [-20.0] * 4)
    mgr = make_manager(need, {"sat_lo": 0.9, "sat_hi": 1.1})
    # The SLOs ask for 1.25 tokens a step and the step yields about 2.6 a
    # request: half the pace is spare, and the rule runs at full strength.
    budget(mgr)
    assert 0.4 < mgr._slo_sat_ema < 0.6 and mgr._slo_use_slo_kernel
    # Steps three times as long: more is asked than a step yields. Once that
    # has lasted, the rule is off, however many requests the engine may hold.
    mgr._slo_step_ms = 30.0
    for _ in range(400):
        budget(mgr)
    assert mgr._slo_sat_ema > 1.1 and not mgr._slo_use_slo_kernel
    # The load is the engine's: a policy reload does not forget it.
    mgr._slo_weights = None
    mgr._apply_slo_policy()
    assert mgr._slo_sat_ema > 1.1
    with pytest.raises(ValueError, match="sat_lo < sat_hi"):
        resolve_slo_policy({"sat_lo": 0.9, "sat_hi": 0.9})


def test_lead_steps_sets_how_far_ahead_a_request_is_judged(monkeypatch):
    monkeypatch.setattr(adaptive_verification, "async_tensor_h2d", lambda *a, **k: 0)
    clock = SimpleNamespace(perf_counter=lambda: 100.0)
    monkeypatch.setattr(adaptive_verification, "time", clock)
    targets = []
    for policy in ({}, {"lead_steps": 2.0}):
        manager = make_manager(np.zeros(1), policy)
        del manager._update_slo_targets
        # 80 ms into its decoding, 50 tokens long when that started.
        manager._slo_start_ms = np.array([100e3 - 80.0])
        manager._slo_start_len = np.array([50.0])
        manager._slo_target_len = None
        manager._update_slo_targets(np.arange(1), np.ones(1, dtype=bool))
        targets.append(float(manager._slo_target_len_np[0]))
    # 8 ms a token, steps of 10 ms: on pace one step from now, or two.
    assert targets == [50.0 + 90.0 / 8.0, 50.0 + 100.0 / 8.0]
    with pytest.raises(ValueError, match="lead_steps"):
        resolve_slo_policy({"lead_steps": -1.0})


def taking_requests(manager: AdaptiveVerificationManager):
    """What `add_request` touches besides the state `make_manager` gives."""
    manager._pending_resets = []
    manager._confidence_probs = torch.ones(8, 4)
    manager._slo_start_ms = np.full(8, np.nan)
    manager._slo_start_len = np.zeros(8)
    manager._slo_seen = False
    manager._slo_one_rank = True
    return manager


def test_slos_are_ignored_on_a_tensor_parallel_group():
    manager = taking_requests(make_manager(np.full(8, np.nan), {}))
    manager._slo_one_rank = False
    manager.add_request(0, slo_tpot_ms=8.0, prefill_len=5)
    assert manager._slo_tpot_ms[0] == 0.0 and not manager._slo_seen
    manager._slo_one_rank = True
    manager.add_request(0, slo_tpot_ms=8.0, prefill_len=5)
    assert manager._slo_tpot_ms[0] == 8.0 and manager._slo_seen


def test_a_request_with_a_bad_slo_value_has_no_slo():
    manager = taking_requests(make_manager(np.full(8, np.nan), {}))
    for value in ("abc", True, float("inf"), float("nan"), [8.0], -1.0, 0):
        manager.add_request(0, slo_tpot_ms=value, prefill_len=5)
        assert manager._slo_tpot_ms[0] == 0.0 and not manager._slo_seen
    # A number that came as a string is a number.
    manager.add_request(0, slo_tpot_ms="8.5", prefill_len=5)
    assert manager._slo_tpot_ms[0] == 8.5 and manager._slo_seen


def test_policy_values_must_be_finite_numbers():
    for policy in (
        {"wl": None},
        {"wl": float("inf")},
        {"margin": float("nan")},
        {"max_loss": True},
        {"wd": "0.5"},
        {"budget_wd": float("nan")},
    ):
        with pytest.raises(ValueError, match="finite number"):
            resolve_slo_policy(policy)


def test_a_policy_file_is_taken_whole_or_not_at_all(tmp_path):
    manager = make_manager(np.zeros(8), {})
    manager._slo_config_policy = dict(manager._slo_policy)
    manager._slo_file = str(tmp_path / "slo.json")
    manager._slo_file_mtime = -1.0

    def reload(text: str, mtime: int) -> dict:
        (tmp_path / "slo.json").write_text(text)
        os.utime(manager._slo_file, (mtime, mtime))
        manager._reload_slo_policy()
        return manager._slo_policy

    assert reload(json.dumps({"wl": 3.0}), 1)["wl"] == 3.0
    # "active" is no key of the policy: the file changes nothing, not even
    # the keys it spells right, and the rule stays on.
    policy = reload(json.dumps({"active": False, "wd": 0.8}), 2)
    assert policy["wl"] == 3.0 and policy["wd"] == 0.5 and policy["enabled"]
    for mtime, text in enumerate(('{"wl": null}', "[1, 2]", '{"wl": 3'), start=3):
        assert reload(text, mtime)["wl"] == 3.0
    assert reload(json.dumps({"enabled": False}), 9)["wl"] == 2.0
    # Whoever drives the engine can check what it runs.
    assert manager.slo_stats()["policy"] == manager._slo_policy


def test_requests_given_up_do_not_open_the_discount():
    # One request to rescue, one behind by more than max_need, six ahead.
    need = np.array([3.0, 31.0] + [-24.0] * 6)
    policy = {"max_need": 15.0, "budget_gate": 0.2}
    undiscounted = budget(make_manager(need, policy | {"discount_budget": False}))
    # One request of eight is short of the gate: the one given up is not counted.
    assert budget(make_manager(need, policy)) == undiscounted
    assert budget(make_manager(need, policy | {"budget_gate": 0.1})) < undiscounted


def test_budget_is_ordered_with_the_weights_the_kernel_holds():
    # The lagging request's first draft outranks the other's at wl = 2
    # (0.8 > 0.798), but not at the 1.99 a scale of 0.99 makes of it.
    survival = np.cumprod(np.array([[0.4] * 4, [0.798] * 4]), axis=1)
    valid = np.ones_like(survival, dtype=bool)

    def first(weights) -> float:
        manager = make_manager(np.array([3.0, 0.0]), {"max_loss": 0.5})
        manager._slo_ctrl_scale, manager._slo_last_scale = 0.99, 1.0
        manager._slo_weights = weights
        expected, _ = manager._discounted_scores(np.arange(2), survival, valid, 8)
        return float(expected[0])

    # No kernel to agree with: ordered at the scale as it is.
    assert first(None) == 0.798
    # The kernel holds the weights of scale 1.0: 0.99 is too close to resend.
    assert first(object()) == 0.4


def test_statistics_average_over_every_step():
    need = np.array([3.0] * 4 + [-20.0] * 4)
    manager = make_manager(need, {})
    for _ in range(3):
        budget(manager)
    stats = manager.slo_stats()
    assert stats["steps"] == 3 and stats["avg_scale"] == 1.0
    assert stats["avg_load"] == pytest.approx(manager._slo_sat_ema, rel=0.05)
    assert stats["avg_loss_pct"] > 0.0
    # Read, they start over.
    assert manager.slo_stats()["steps"] == 0
