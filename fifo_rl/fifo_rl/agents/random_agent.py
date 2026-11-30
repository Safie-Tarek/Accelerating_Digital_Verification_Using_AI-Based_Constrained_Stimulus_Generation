"""The random baseline agent: picks a block uniformly at random at every step.

    agent.name          "random"
    agent.act(state)    -> block id (int); the state is ignored
    = "an engineer who picks test blocks without looking at coverage"

The constrained-random baseline (always BASELINE) is BaselineAgent in scripts/run_campaign.py.
"""

import numpy as np

from fifo_rl.plan.actions import N_ACTIONS


class RandomAgent:
    name = "random"

    def __init__(self, n_actions=N_ACTIONS, seed=0):
        """Input:  n_actions, how many blocks to choose from (9);
                seed, seed of the agent's own random generator.
        Output: nothing.
        Logic:  the agent has its own generator, separate from the per-test seeds, so the
                choice of block and the randomness inside a test never share numbers.
        """
        if n_actions < 1:
            raise ValueError(f"n_actions must be at least 1, got {n_actions}")
        self.n_actions = n_actions
        self.rng = np.random.default_rng(seed)

    def act(self, state):
        """Input:  state (ignored).
        Output: a block id in 0 .. n_actions-1, each equally likely.
        """
        return int(self.rng.integers(self.n_actions))
