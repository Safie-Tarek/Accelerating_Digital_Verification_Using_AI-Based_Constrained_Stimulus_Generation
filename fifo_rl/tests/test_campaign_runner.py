"""Tests for fifo_rl/campaign: CampaignStore, TrajectoryBuilder, CampaignRunner (incl. step 2, block costs, warm-ups)."""

import numpy as np
import pytest

from fifo_rl.campaign.campaign_runner import CampaignRunner, RunConfig, warmup_block_ids
from fifo_rl.campaign.campaign_store import CampaignStore
from fifo_rl.campaign.reward_attributor import RewardAttributor
from fifo_rl.campaign.trajectory_builder import TrajectoryBuilder
from fifo_rl.config import load_config
from fifo_rl.launchers.base import RunOutput, SimulationError, SimulatorLauncher
from fifo_rl.launchers.fake_launcher import FakeLauncher, format_report
from fifo_rl.plan.actions import ACTIONS, ACTION_INDEX, END_TEST_ID
from fifo_rl.plan.stimulus_plan import StimulusPlan
from fifo_rl.questa.report_parser import ReportError


WRITE, IDLE = ACTION_INDEX["WRITE"], ACTION_INDEX["IDLE"]


GOOD_PLAN = [ACTION_INDEX[n] for n in
             ("WRITE", "IDLE", "READ", "WRITE_READ", "IDLE", "WRITE", "WRITE_READ", "IDLE", "RESET_TRAFFIC")]


def bins(*indices):
    hit = np.zeros(64, dtype=bool)
    hit[list(indices)] = True
    return hit


def plan_of(*actions):
    plan = StimulusPlan(0, 0, 10)
    for i, a in enumerate(actions):
        plan.add(a, np.full(3, i, dtype=np.float32))
    return plan


class ScriptedAgent:
    """Replays one action list per test (as many tests as lists), like a learning agent."""
    name = "scripted"

    def __init__(self, *plans):
        self.queue = [a for plan in plans for a in plan]
        self.observed = []
        self.steps = 0

    def act(self, state):
        return self.queue.pop(0)

    def observe(self, s, a, r, s2, done):
        self.observed.append((a, r, done))
        self.steps += 1

    def learn(self):
        return 0.5


def runner(tmp_path, launcher=None, **kw):
    config = RunConfig(campaign_budget=kw.pop("budget", 5), run_root=tmp_path / "sims", **kw)
    return CampaignRunner(config, launcher or FakeLauncher())


class BrokenLauncher(SimulatorLauncher):
    """Writes a report and a result file that says the test failed / ran the wrong number of cycles."""

    def __init__(self, result_text):
        self.result_text = result_text

    def launch(self, plan_file, seed, run_dir):
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "coverage.txt").write_text(format_report(np.zeros(64)))
        (run_dir / "result.txt").write_text(self.result_text)
        return RunOutput(run_dir, plan_file, run_dir / "coverage.txt", run_dir / "result.txt", None, 0.0, 0.0)


BASELINE_ID, RAND50_ID = ACTION_INDEX["BASELINE"], ACTION_INDEX["RAND50"]


# ---------- CampaignStore ----------


def test_store_commits_and_ends():
    store = CampaignStore(budget=2)
    assert store.commit(bins(1, 2)) == 2 and store.tests_left == 1 and not store.done()
    store.commit(bins(2, 3))
    assert store.n_covered == 3 and store.done()
    with pytest.raises(ValueError):
        store.commit(bins())
    store.reset()
    assert store.n_covered == 0 and store.tests_left == 2


def test_store_ends_when_all_covered():
    store = CampaignStore(budget=5)
    store.commit(np.ones(64, bool))
    assert store.all_covered() and store.done()


# ---------- TrajectoryBuilder ----------


def test_one_transition_per_action_linked_by_next_state():
    plan = plan_of(WRITE, IDLE, END_TEST_ID)
    res = RewardAttributor().attribute(plan, bins(0), bins())
    next_state = np.full(3, 9, dtype=np.float32)
    ts = TrajectoryBuilder().build(plan, res, next_state, done=True)
    assert [t.action for t in ts] == [WRITE, IDLE, END_TEST_ID]
    assert [t.reward for t in ts] == list(res.rewards)    # each keeps its own reward
    np.testing.assert_array_equal(ts[0].next_state, plan.actions[1].state)
    np.testing.assert_array_equal(ts[1].next_state, plan.actions[2].state)
    np.testing.assert_array_equal(ts[2].next_state, next_state)
    assert [t.done for t in ts] == [False, False, True]


# ---------- CampaignRunner ----------


def test_good_plan_closes_in_one_test_and_trains_the_agent(tmp_path):
    r = runner(tmp_path)
    agent = ScriptedAgent(GOOD_PLAN + [END_TEST_ID], GOOD_PLAN + [END_TEST_ID])
    result = r.run_campaign(agent, train=True)
    assert result.closed and result.final_bins == 64
    assert result.tests_used <= 2                          # RESET_TRAFFIC is random: rarely a 2nd test
    test = result.tests[0]
    assert test.plan.n_blocks == 9 and test.plan.sim_cycles() == 67
    assert (tmp_path / "sims" / "current" / "plan.txt").is_file()
    assert len(agent.observed) == sum(len(t.plan) for t in result.tests)
    assert agent.observed[-1][2] is True                   # done only on the last transition
    assert all(done is False for _, _, done in agent.observed[:-1])
    assert result.losses and r.state_size == 93 and r.n_actions == 9


def test_campaign_uses_the_whole_budget_when_it_does_not_close(tmp_path):
    r = runner(tmp_path, budget=3)
    result = r.run_campaign(ScriptedAgent([IDLE, END_TEST_ID], [IDLE, END_TEST_ID], [IDLE, END_TEST_ID]))
    assert result.tests_used == 3 and not result.closed
    assert result.tests[1].attribution.new_bins == 0       # the same test again finds nothing new
    assert result.tests[1].attribution.rewards[-1] == pytest.approx(-1 / 64)


def test_seeds_differ_per_test_and_repeat_per_base_seed(tmp_path):
    config = RunConfig(base_seed=4)
    assert config.seed_for(0, 0) != config.seed_for(0, 1) != config.seed_for(1, 0)
    assert config.seed_for(2, 3) == RunConfig(base_seed=4).seed_for(2, 3) < 2 ** 32


def test_keep_runs_gives_one_folder_per_test(tmp_path):
    r = runner(tmp_path, budget=2, keep_runs=True)
    r.run_campaign(ScriptedAgent([END_TEST_ID], [END_TEST_ID]))
    assert sorted(p.name for p in (tmp_path / "sims").iterdir()) == ["c00000_t000", "c00000_t001"]


def test_failed_or_misapplied_tests_stop_the_campaign(tmp_path):
    with pytest.raises(SimulationError, match="failed"):
        runner(tmp_path, launcher=BrokenLauncher("passed=0 errors=1")).run_campaign(ScriptedAgent([END_TEST_ID]))
    with pytest.raises(SimulationError, match="not applied"):
        runner(tmp_path, launcher=BrokenLauncher("passed=1 cycles=99")).run_campaign(ScriptedAgent([END_TEST_ID]))


# ---------- random block cost (random_block_cost / random_blocks) ----------


def test_config_keys_become_block_costs():
    from fifo_rl.campaign.campaign_runner import random_block_costs
    cfg = load_config()
    assert cfg["random_block_cost"] == 0.0 and cfg["random_blocks"] == ["BASELINE", "RAND50"]
    assert random_block_costs(cfg) == {BASELINE_ID: 0.0, RAND50_ID: 0.0}
    assert random_block_costs({**cfg, "random_block_cost": 0.5}) == {BASELINE_ID: 0.5, RAND50_ID: 0.5}
    with pytest.raises(ValueError, match="unknown block"):
        random_block_costs({**cfg, "random_blocks": ["BASELIN"]})
    assert RunConfig.from_cfg({**cfg, "random_block_cost": 0.25}).block_costs[RAND50_ID] == 0.25


def test_runner_charges_the_cost_and_logs_the_random_blocks(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    plan = [BASELINE_ID, BASELINE_ID, END_TEST_ID]
    rewards = {}
    for cost in (0.0, 1.0):
        cfg = load_config(overrides={"random_block_cost": cost, "campaign_budget": 1, "reward_mode": "test"})  # step 1
        r = CampaignRunner(RunConfig.from_cfg(cfg, run_root=tmp_path / f"c{cost}"), FakeLauncher())
        agent = ScriptedAgent(plan)
        r.run_campaign(agent, train=True)
        rewards[cost] = [rw for _, rw, _ in agent.observed]
    assert rewards[1.0][0] == pytest.approx(rewards[0.0][0] - 1 / 64)  # one block = cost x scale (1/64)
    assert rewards[1.0][2] == pytest.approx(rewards[0.0][2])           # END_TEST is not a random block


WRITE, IDLE, READ = ACTION_INDEX["WRITE"], ACTION_INDEX["IDLE"], ACTION_INDEX["READ"]


# ---------- runner + script ----------


def test_runner_in_action_mode_closes_with_the_good_plan(tmp_path):
    config = RunConfig(campaign_budget=3, run_root=tmp_path / "sims", reward_mode="action")
    r = CampaignRunner(config, FakeLauncher(per_action=True))
    agent = ScriptedAgent(GOOD_PLAN + [END_TEST_ID], GOOD_PLAN + [END_TEST_ID])
    result = r.run_campaign(agent, train=True)
    first = result.tests[0].attribution
    assert first.mode == "action" and len(first.block_new_bins) == 9
    assert sum(first.block_new_bins) <= first.new_bins
    assert agent.observed[0][1] > 0                       # the first block is rewarded at once


def test_action_mode_with_a_step1_launcher_stops(tmp_path):
    config = RunConfig(campaign_budget=3, run_root=tmp_path / "sims", reward_mode="action")
    with pytest.raises(ReportError):
        CampaignRunner(config, FakeLauncher()).run_campaign(ScriptedAgent([WRITE, END_TEST_ID]))


def test_unknown_reward_mode(tmp_path):
    with pytest.raises(ValueError, match="reward_mode"):
        CampaignRunner(RunConfig(reward_mode="block"), FakeLauncher())


BASELINE = ACTION_INDEX["BASELINE"]


ALL_BLOCKS = tuple(a.id for a in ACTIONS if a.id != END_TEST_ID)


class Baseline:
    """Always BASELINE (full plans): closes a campaign in about 2 tests."""
    name = "baseline"

    def act(self, state):
        return BASELINE


def varied_start_runner(tmp_path, **kw):
    return CampaignRunner(RunConfig(run_root=tmp_path / "sims", **kw), FakeLauncher())


# ---------- the store ----------


def test_preload_covers_bins_but_is_not_a_test():
    store = CampaignStore(5)
    assert store.preload(bins(1, 2)) == 2
    assert store.tests_done == 0 and store.tests_left == 5 and store.history == []
    store.commit(bins(2, 3))
    assert store.n_covered == 3
    with pytest.raises(ValueError, match="start of a campaign"):
        store.preload(bins(4))
    with pytest.raises(ValueError, match="shape"):
        CampaignStore(5).preload(np.ones(10, bool))


# ---------- the runner ----------


def test_warm_up_is_off_by_default(tmp_path):
    r = varied_start_runner(tmp_path)
    for _ in range(3):
        c = r.run_campaign(Baseline())
        assert (c.warmup, c.start_bins) == ((), 0) and c.tests[0].total_bins == c.tests[0].attribution.new_bins


def test_warm_ups_are_varied_and_are_not_tests(tmp_path):
    r = varied_start_runner(tmp_path, warmup_max_blocks=4, warmup_blocks=ALL_BLOCKS)
    results = [r.run_campaign(Baseline()) for _ in range(60)]
    assert {len(c.warmup) for c in results} == {0, 1, 2, 3, 4}                      # 0..warmup_max_blocks
    assert len({b for c in results for b in c.warmup}) >= 6                          # many kinds of blocks
    assert len({c.start_bins for c in results}) >= 10                                # many different starts
    for c in results:
        first = c.tests[0]
        assert first.total_bins - first.attribution.new_bins == c.start_bins         # started with those bins
        assert int(first.plan.actions[0].state[:64].sum()) == c.start_bins          # and the agent saw them
        assert first.test_no == 0 and first.plan.actions[0].state[-1] == 1.0         # full budget left
        assert c.total_cycles == sum(t.plan.sim_cycles() for t in c.tests)           # warm-up cycles not counted
        assert END_TEST_ID not in c.warmup


def test_warm_ups_draw_only_from_warmup_blocks(tmp_path):
    r = varied_start_runner(tmp_path, warmup_max_blocks=3, warmup_blocks=(ACTION_INDEX["WRITE"], ACTION_INDEX["READ"]))
    seen = {b for _ in range(30) for b in (r.reset(), r.warmup)[1][0]}
    assert seen == {ACTION_INDEX["WRITE"], ACTION_INDEX["READ"]}


def test_warm_ups_replay_with_the_same_seed_and_keep_the_test_seeds(tmp_path):
    def run(name, seed, **kw):
        r = varied_start_runner(tmp_path / name, base_seed=seed, **kw)
        return [(c.warmup, c.start_bins, c.tests[0].seed) for c in (r.run_campaign(Baseline()) for _ in range(10))]
    on = dict(warmup_max_blocks=4, warmup_blocks=ALL_BLOCKS)
    a = run("a", 3, **on)
    assert a == run("b", 3, **on) and a != run("c", 4, **on)
    assert [x[2] for x in a] == [x[2] for x in run("d", 3)]                          # test seeds unchanged


def test_a_warm_up_that_would_close_everything_is_dropped(tmp_path):
    r = varied_start_runner(tmp_path, warmup_max_blocks=60, warmup_blocks=(BASELINE,))
    dropped = 0
    for _ in range(10):
        r.reset()
        assert not r.store.all_covered()
        dropped += len(r.warmup[0]) > 0 and r.warmup[1] == 0
    assert dropped >= 1


def test_bad_warm_up_settings_are_refused(tmp_path):
    with pytest.raises(ValueError, match="warmup_blocks"):
        warmup_block_ids(load_config(overrides={"warmup_blocks": ["END_TEST"]}))
    with pytest.raises(ValueError, match="warmup_blocks"):
        warmup_block_ids(load_config(overrides={"warmup_max_blocks": 2, "warmup_blocks": []}))
    with pytest.raises(ValueError, match="warmup_max_blocks"):
        varied_start_runner(tmp_path, warmup_max_blocks=-1, warmup_blocks=ALL_BLOCKS)
    with pytest.raises(ValueError, match="warmup_blocks"):
        varied_start_runner(tmp_path, warmup_max_blocks=2)
