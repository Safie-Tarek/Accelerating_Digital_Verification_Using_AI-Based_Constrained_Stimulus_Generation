"""Tests for fifo_rl/campaign/metrics.py: campaign numbers and the shared checkpoint-selection rule (score)."""

import pytest

from scripts import run_campaign


class _Result:
    def __init__(self, tests_used, closed, cycles=100):
        self.tests_used, self.closed, self.total_cycles = tests_used, closed, cycles
        self.tests, self.final_bins, self.episode_return, self.wall_time = [], 64, 0.0, 0.0


# ---------- the shared checkpoint-selection rule ----------


def test_a_failed_campaign_is_charged_the_whole_budget():
    s = run_campaign.summarize([_Result(2, True), _Result(5, False)], budget=30)  # stopped early, still 30
    assert s["tests_charged"]["mean"] == pytest.approx(16.0)
    assert s["tests_used"]["mean"] == pytest.approx(3.5)


def test_score_prefers_fewer_expected_tests_over_closure_rate():
    """The case of docs/results/fifo_rl_finetune_results.md round 2: 99.5% closure in 1.77 tests must beat
    100% closure in 3.86 tests (the old closure-first rule picked the second)."""
    fast = run_campaign.summarize([_Result(1, True)] * 199 + [_Result(30, False)], budget=30)  # 1.145 expected
    slow = run_campaign.summarize([_Result(4, True)] * 200, budget=30)
    assert fast["closure_rate"] < slow["closure_rate"]
    assert run_campaign.score(fast) > run_campaign.score(slow)


def test_score_breaks_ties_on_cycles():
    short = run_campaign.summarize([_Result(2, True, cycles=200)], budget=30)
    long = run_campaign.summarize([_Result(2, True, cycles=300)], budget=30)
    assert run_campaign.score(short) > run_campaign.score(long)
