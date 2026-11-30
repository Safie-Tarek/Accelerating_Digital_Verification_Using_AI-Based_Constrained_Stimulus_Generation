"""Evaluation helper shared by the agents.

    GreedyWrapper(agent)   makes a learning agent (act(state, greedy)) play without exploring:
                           used for validation and evaluation in scripts/run_campaign.py.

The campaign-level numbers (closure rate, tests, cycles, ...) are computed by
scripts/run_campaign.py (summarize, score).
"""


class GreedyWrapper:
    """Makes a learning agent (act(state, greedy)) play without exploring, for evaluation."""

    def __init__(self, agent):
        self.agent = agent
        self.name = agent.name

    def act(self, state):
        return self.agent.act(state, greedy=True)
