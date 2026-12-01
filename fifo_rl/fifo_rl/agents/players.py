"""Players that do not learn: used for validation, evaluation and as the constrained-random baseline.

    GreedyWrapper(agent)       a learning agent playing its most likely / best-scored block
    SampledPlay(agent, seed)   an A2C agent playing by its policy's dice (repeatable from the seed)
    BaselineAgent()            constrained random in plans: always BASELINE (the reference)
"""

import numpy as np

from fifo_rl.plan.actions import ACTION_INDEX


class GreedyWrapper:
    """Makes a learning agent (act(state, greedy)) play without exploring, for evaluation."""

    def __init__(self, agent):
        self.agent = agent
        self.name = agent.name

    def act(self, state):
        return self.agent.act(state, greedy=True)


class SampledPlay:
    """An A2C agent playing by its policy's dice (act(state, greedy=False)) without learning.
    The dice are re-seeded from the eval seed, so the same checkpoint and seed replay the same blocks."""

    def __init__(self, agent, seed):
        self.agent = agent
        self.name = f"{agent.name}_sampled"
        agent.rng = np.random.default_rng(seed)

    def act(self, state):
        return self.agent.act(state, greedy=False)

class BaselineAgent:
    """Constrained-random baseline: always BASELINE (70/30/10, the FIFO_test knobs); never ends a plan
    itself, so every test is a full plan (plan_max_len blocks, END_TEST forced)."""
    name = "baseline"

    def act(self, state):
        return ACTION_INDEX["BASELINE"]
