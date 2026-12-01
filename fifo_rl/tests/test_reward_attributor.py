"""Tests for fifo_rl/campaign/reward_attributor.py: step 1 / step 2 reward split, cycle and block costs."""

import numpy as np
import pytest

from fifo_rl.campaign.reward_attributor import ActionRewardAttributor, RewardAttributor
from fifo_rl.plan.actions import ACTION_INDEX, END_TEST_ID
from fifo_rl.plan.stimulus_plan import StimulusPlan
from fifo_rl.reward import RewardConfig


WRITE, IDLE = ACTION_INDEX["WRITE"], ACTION_INDEX["IDLE"]


def bins(*indices):
    hit = np.zeros(64, dtype=bool)
    hit[list(indices)] = True
    return hit


def plan_of(*actions):
    plan = StimulusPlan(0, 0, 10)
    for i, a in enumerate(actions):
        plan.add(a, np.full(3, i, dtype=np.float32))
    return plan


BASELINE_ID, RAND50_ID = ACTION_INDEX["BASELINE"], ACTION_INDEX["RAND50"]


NO_REWARD = RewardConfig(step_cost=0, closure_bonus=0, scale=1)


# ---------- RewardAttributor ----------


def test_step1_reward_goes_to_end_test():
    plan = plan_of(WRITE, IDLE, END_TEST_ID)
    res = RewardAttributor().attribute(plan, bins(0, 1, 2), covered_before=bins(0))
    assert res.new_bins == 2 and not res.closed_now and res.mode == "test"
    assert res.rewards == (0.0, 0.0, pytest.approx((2 - 1) / 64))


def test_closing_test_gets_the_bonus():
    res = RewardAttributor().attribute(plan_of(END_TEST_ID), np.ones(64, bool), covered_before=bins(*range(60)))
    assert res.closed_now and res.rewards[-1] == pytest.approx((4 - 1 + 10) / 64)


def test_cycle_cost_charges_every_block():
    plan = plan_of(WRITE, IDLE, END_TEST_ID)
    res = RewardAttributor(RewardConfig(step_cost=0, closure_bonus=0, scale=1), cycle_cost=0.5).attribute(
        plan, bins(), bins())
    assert res.rewards == (-5.0, -2.0, 0.0)               # 10 and 4 cycles x 0.5


def test_attributor_needs_a_closed_plan():
    with pytest.raises(ValueError):
        RewardAttributor().attribute(plan_of(WRITE), bins(), bins())


# ---------- random block cost (random_block_cost / random_blocks) ----------


def test_block_cost_charges_only_the_named_blocks():
    plan = plan_of(BASELINE_ID, WRITE, RAND50_ID, END_TEST_ID)
    res = RewardAttributor(NO_REWARD, block_costs={BASELINE_ID: 0.5, RAND50_ID: 0.5}).attribute(plan, bins(), bins())
    assert res.rewards == (-0.5, 0.0, -0.5, 0.0)


def test_block_cost_adds_to_the_cycle_cost_in_step_2():
    from fifo_rl.campaign.reward_attributor import ActionRewardAttributor
    plan = plan_of(BASELINE_ID, WRITE, END_TEST_ID)
    hits = np.array([bins(1, 2), bins(3)])
    res = ActionRewardAttributor(NO_REWARD, cycle_cost=0.1, block_costs={BASELINE_ID: 1.0}).attribute(
        plan, bins(1, 2, 3), bins(), hits)
    assert res.rewards == pytest.approx((2 - 0.1 * 18 - 1.0, 1 - 0.1 * 10, 0.0))
    assert res.block_new_bins == (2, 1)  # the coverage numbers are not changed by the cost


def test_zero_cost_gives_exactly_todays_rewards():
    plan = plan_of(BASELINE_ID, RAND50_ID, END_TEST_ID)
    before = RewardAttributor().attribute(plan, bins(0, 1, 2), bins(0))
    after = RewardAttributor(block_costs={BASELINE_ID: 0.0, RAND50_ID: 0.0}).attribute(plan, bins(0, 1, 2), bins(0))
    assert before.rewards == after.rewards


def test_negative_block_cost_is_refused():
    with pytest.raises(ValueError, match="block costs"):
        RewardAttributor(block_costs={BASELINE_ID: -1.0})


WRITE, IDLE, READ = ACTION_INDEX["WRITE"], ACTION_INDEX["IDLE"], ACTION_INDEX["READ"]


# ---------- ActionRewardAttributor ----------


def test_first_block_to_hit_a_bin_gets_it():
    plan = plan_of(WRITE, IDLE, READ, END_TEST_ID)
    action_hits = np.array([bins(1, 2), bins(2, 3), bins(4)])
    res = ActionRewardAttributor().attribute(plan, bins(1, 2, 3, 4, 5), bins(1), action_hits)
    assert res.mode == "action" and res.block_new_bins == (1, 1, 1)       # bin 1 was covered before
    assert res.rewards[:3] == pytest.approx((1 / 64, 1 / 64, 1 / 64))
    assert res.rewards[3] == pytest.approx((1 - 1) / 64)                  # bin 5: only the reset cycle hit it


def test_total_reward_equals_step1():
    rng = np.random.default_rng(0)
    plan = plan_of(WRITE, IDLE, READ, END_TEST_ID)
    for _ in range(50):
        action_hits = rng.random((3, 64)) < 0.3
        test_hits = action_hits.any(axis=0) | (rng.random(64) < 0.1)
        before = rng.random(64) < 0.5
        step1 = RewardAttributor().attribute(plan, test_hits, before)
        step2 = ActionRewardAttributor().attribute(plan, test_hits, before, action_hits)
        assert sum(step2.rewards) == pytest.approx(sum(step1.rewards))
        assert step2.new_bins == step1.new_bins and step2.closed_now == step1.closed_now


def test_closing_bonus_and_step_cost_stay_on_end_test():
    plan = plan_of(WRITE, END_TEST_ID)
    res = ActionRewardAttributor().attribute(plan, np.ones(64, bool), bins(*range(60)), np.ones((1, 64), bool))
    assert res.rewards == pytest.approx((4 / 64, (-1 + 10) / 64))


def test_bad_action_hits_are_rejected():
    plan = plan_of(WRITE, END_TEST_ID)
    with pytest.raises(ValueError, match="needs the per-block hits"):
        ActionRewardAttributor().attribute(plan, bins(1), bins())
    with pytest.raises(ValueError, match="disagree"):
        ActionRewardAttributor().attribute(plan, bins(1), bins(), np.array([bins(2)]))
