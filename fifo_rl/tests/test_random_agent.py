"""Tests for the random baseline agent (plan-based blocks)."""

import numpy as np
import pytest

from fifo_rl.agents.random_agent import RandomAgent
from fifo_rl.plan.actions import N_ACTIONS


def test_picks_every_block_uniformly():
    agent = RandomAgent(seed=0)
    picks = [agent.act(None) for _ in range(9000)]
    assert set(picks) == set(range(N_ACTIONS))
    counts = np.bincount(picks, minlength=N_ACTIONS)
    assert counts.min() > 800 and counts.max() < 1200


def test_same_seed_same_choices():
    a, b = RandomAgent(seed=4), RandomAgent(seed=4)
    assert [a.act(None) for _ in range(50)] == [b.act(None) for _ in range(50)]


def test_needs_at_least_one_block():
    with pytest.raises(ValueError):
        RandomAgent(n_actions=0)
