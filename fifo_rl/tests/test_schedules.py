"""Tests for fifo_rl/agents/schedules.py (epsilon schedules)."""

import math

import pytest

from fifo_rl.agents.schedules import ExpEpsilon, LinearEpsilon, make_schedule
from fifo_rl.config import load_config


def test_linear_end_points_and_midpoint():
    s = LinearEpsilon(1.0, 0.05, 1000)
    assert s.value(0) == 1.0
    assert s.value(500) == pytest.approx(0.525)
    assert s.value(1000) == pytest.approx(0.05)
    assert s.value(10**6) == pytest.approx(0.05)
    assert s.value(-5) == 1.0


def test_linear_never_increases():
    s = LinearEpsilon(1.0, 0.05, 300)
    values = [s.value(t) for t in range(400)]
    assert all(a >= b for a, b in zip(values, values[1:]))


def test_exp_decay():
    s = ExpEpsilon(1.0, 0.05, 1000)
    assert s.value(0) == 1.0
    assert s.value(1000) == pytest.approx(0.05 + 0.95 / math.e)
    assert 0.05 < s.value(20_000) < 0.0501


@pytest.mark.parametrize("cls", [LinearEpsilon, ExpEpsilon])
def test_bad_schedule_arguments(cls):
    with pytest.raises(ValueError):
        cls(0.05, 1.0, 100)   # end above start
    with pytest.raises(ValueError):
        cls(1.0, 0.05, 0)


def test_make_schedule_from_config():
    cfg = load_config()
    assert isinstance(make_schedule(cfg), LinearEpsilon)
    assert isinstance(make_schedule({**cfg, "eps_schedule": "exp"}), ExpEpsilon)
    with pytest.raises(ValueError):
        make_schedule({**cfg, "eps_schedule": "cosine"})
