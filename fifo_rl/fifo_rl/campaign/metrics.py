"""Campaign numbers and logs: what is written to tests.csv / eval.csv / summary.json, and the one
checkpoint-selection rule (score) shared by every agent.
"""

import statistics
from collections import Counter

from fifo_rl.plan.actions import ACTIONS

TEST_FIELDS = ("phase", "agent", "reward_mode", "campaign", "test", "seed", "n_blocks", "actions", "forced_end",
               "cycles", "new_bins", "block_new_bins", "total_bins", "reward", "passed", "sim_time", "report_time",
               "wall_time", "epsilon", "loss", "policy_loss", "value_loss", "entropy", "ent_coef", "n_random_blocks")
EVAL_FIELDS = ("campaign", "step", "epsilon", "closure_rate", "tests_used_mean", "tests_to_close_mean",
               "tests_charged_mean", "cycles_per_campaign_mean", "return_mean", "random_block_share", "best")
A2C_STATS = ("policy_loss", "value_loss", "entropy", "ent_coef")  # A2CAgent.last_stats keys logged per training test


def row_for_test(phase, agent_name, summary, epsilon=None, losses=(), stats=None, random_names=()):
    """Input: phase name, agent name, a TestSummary, epsilon, the test's learn() losses, the
           agent's last_stats (A2C only, given when the test had an update), and the names of the
           random blocks (cfg random_blocks). Output: a CSV row."""
    stats = stats or {}
    plan, out = summary.plan, summary.output
    return {"phase": phase, "agent": agent_name, "reward_mode": summary.attribution.mode,
            "campaign": summary.campaign, "test": summary.test_no,
            "seed": summary.seed, "n_blocks": plan.n_blocks,
            "actions": " ".join(pa.spec.name for pa in plan.actions),
            "forced_end": int(plan.actions[-1].forced), "cycles": plan.sim_cycles(),
            "new_bins": summary.attribution.new_bins,
            "block_new_bins": " ".join(str(n) for n in summary.attribution.block_new_bins),
            "total_bins": summary.total_bins,
            "reward": round(sum(summary.attribution.rewards), 6), "passed": int(summary.result.passed),
            "sim_time": round(out.sim_time, 4), "report_time": round(out.report_time, 4),
            "wall_time": round(out.wall_time, 4), "epsilon": "" if epsilon is None else round(epsilon, 4),
            "loss": round(statistics.fmean(losses), 6) if losses else "",
            **{k: round(stats[k], 6) if k in stats else "" for k in A2C_STATS},
            "n_random_blocks": sum(pa.spec.name in random_names for pa in plan.actions)}

def _stats(values):
    return {"mean": statistics.fmean(values), "median": statistics.median(values)} if values else None

def summarize(results, budget=None, random_names=()):
    """Input: a list of CampaignResult; budget, tests per campaign (campaign_budget); random_names,
           the random blocks (cfg random_blocks) for random_block_share.
    Output: dict of campaign-level numbers (see the module doc). tests_charged = tests used by a
            campaign that closed, the full budget for one that did not (also one stopped early by a
            failed test); it is what score() ranks on. Without a budget it is None.
    """
    closed = [r for r in results if r.closed]
    tests = [t for r in results for t in r.tests]
    counts = Counter(pa.spec.name for t in tests for pa in t.plan.actions)
    return {
        "campaigns": len(results),
        "closure_rate": len(closed) / len(results) if results else 0.0,
        "tests_used": _stats([r.tests_used for r in results]),
        "tests_to_close": _stats([r.tests_used for r in closed]),
        "tests_charged": _stats([r.tests_used if r.closed else budget for r in results]) if budget else None,
        "cycles_per_campaign": _stats([r.total_cycles for r in results]),
        "cycles_to_close": _stats([r.total_cycles for r in closed]),
        "final_bins": _stats([r.final_bins for r in results]),
        "return": _stats([r.episode_return for r in results]),
        "blocks_per_test": _stats([t.plan.n_blocks for t in tests]),
        "wall_time_per_test_s": _stats([t.output.wall_time for t in tests]),
        "sim_time_per_test_s": _stats([t.output.sim_time for t in tests]),
        "wall_time_per_campaign_s": _stats([r.wall_time for r in results]),
        "action_counts": {spec.name: counts.get(spec.name, 0) for spec in ACTIONS},
        "random_block_share": random_share(counts, random_names),
        "start_bins": _stats([getattr(r, "start_bins", 0) for r in results]),   # warm-up coverage
    }

def random_share(counts, random_names):
    """Input: block name -> times chosen, the random block names.
    Output: share of the chosen blocks (END_TEST not counted) that are random blocks, 0.0 if none."""
    chosen = sum(n for name, n in counts.items() if name != "END_TEST")
    return sum(counts.get(name, 0) for name in random_names) / chosen if chosen else 0.0

def score(summary):
    """The one checkpoint-selection rule, the same for every agent (DQN, DDQN, A2C).

    Input:  a summary made with a budget (summarize(results, budget)).
    Output: sort key, larger = better: fewer expected tests, then fewer cycles.
    Logic:  expected tests = mean of tests_charged (a campaign that does not close costs the full
            budget). The old rule ranked closure rate first, so one more closed campaign out of 200
            outweighed doubling the tests (docs/results/fifo_rl_finetune_results.md); here a failed
            campaign is simply expensive.
    """
    tests = summary["tests_charged"]["mean"] if summary.get("tests_charged") else float("inf")
    cycles = summary["cycles_per_campaign"]["mean"] if summary["cycles_per_campaign"] else float("inf")
    return (-tests, -cycles)
