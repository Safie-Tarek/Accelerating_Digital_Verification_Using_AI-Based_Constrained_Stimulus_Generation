"""Tests for the varied start coverage: campaigns that start after a random warm-up (warmup_* keys)."""

import csv

import numpy as np
import pytest

from fifo_rl.agents.a2c import A2CAgent
from fifo_rl.campaign.campaign_runner import CampaignRunner, RunConfig, warmup_block_ids
from fifo_rl.campaign.campaign_store import CampaignStore
from fifo_rl.config import load_config
from fifo_rl.launchers.fake_launcher import FakeLauncher
from fifo_rl.plan.actions import ACTION_INDEX, ACTIONS, END_TEST_ID
from scripts import run_campaign

BASELINE = ACTION_INDEX["BASELINE"]
ALL_BLOCKS = tuple(a.id for a in ACTIONS if a.id != END_TEST_ID)


def bins(*indices):
    hit = np.zeros(64, dtype=bool)
    hit[list(indices)] = True
    return hit


class Baseline:
    """Always BASELINE (full plans): closes a campaign in about 2 tests."""
    name = "baseline"

    def act(self, state):
        return BASELINE


def runner(tmp_path, **kw):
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
    r = runner(tmp_path)
    for _ in range(3):
        c = r.run_campaign(Baseline())
        assert (c.warmup, c.start_bins) == ((), 0) and c.tests[0].total_bins == c.tests[0].attribution.new_bins


def test_warm_ups_are_varied_and_are_not_tests(tmp_path):
    r = runner(tmp_path, warmup_max_blocks=4, warmup_blocks=ALL_BLOCKS)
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
    r = runner(tmp_path, warmup_max_blocks=3, warmup_blocks=(ACTION_INDEX["WRITE"], ACTION_INDEX["READ"]))
    seen = {b for _ in range(30) for b in (r.reset(), r.warmup)[1][0]}
    assert seen == {ACTION_INDEX["WRITE"], ACTION_INDEX["READ"]}


def test_warm_ups_replay_with_the_same_seed_and_keep_the_test_seeds(tmp_path):
    def run(name, seed, **kw):
        r = runner(tmp_path / name, base_seed=seed, **kw)
        return [(c.warmup, c.start_bins, c.tests[0].seed) for c in (r.run_campaign(Baseline()) for _ in range(10))]
    on = dict(warmup_max_blocks=4, warmup_blocks=ALL_BLOCKS)
    a = run("a", 3, **on)
    assert a == run("b", 3, **on) and a != run("c", 4, **on)
    assert [x[2] for x in a] == [x[2] for x in run("d", 3)]                          # test seeds unchanged


def test_a_warm_up_that_would_close_everything_is_dropped(tmp_path):
    r = runner(tmp_path, warmup_max_blocks=60, warmup_blocks=(BASELINE,))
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
        runner(tmp_path, warmup_max_blocks=-1, warmup_blocks=ALL_BLOCKS)
    with pytest.raises(ValueError, match="warmup_blocks"):
        runner(tmp_path, warmup_max_blocks=2)


# ---------- the phases ----------

def test_warm_up_only_in_the_chosen_phases():
    cfg = load_config(overrides={"warmup_max_blocks": 3})
    launcher = FakeLauncher()
    assert run_campaign.make_runner(cfg, launcher, "x", 0, phase="train").config.warmup_max_blocks == 3
    assert run_campaign.make_runner(cfg, launcher, "x", 1000, phase="validation").config.warmup_max_blocks == 3
    assert run_campaign.make_runner(cfg, launcher, "x", 2000, phase="eval").config.warmup_max_blocks == 0
    cfg_eval = load_config(overrides={"warmup_max_blocks": 3, "warmup_phases": ["eval"]})
    assert run_campaign.make_runner(cfg_eval, launcher, "x", 0, phase="train").config.warmup_max_blocks == 0
    assert run_campaign.make_runner(cfg_eval, launcher, "x", 2000, phase="eval").config.warmup_max_blocks == 3
    with pytest.raises(SystemExit, match="warmup_phases"):
        run_campaign.warmup_phases(load_config(overrides={"warmup_phases": ["training"]}))


def test_training_and_validation_start_after_warm_ups(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = load_config(overrides={"n_campaigns": 6, "eval_every": 3, "eval_campaigns": 5, "campaign_budget": 6,
                                 "reward_mode": "action", "gamma": 0.99, "a2c_hidden": [16, 16],
                                 "warmup_max_blocks": 4})
    run_campaign.train(cfg, tmp_path / "out", A2CAgent, verbose=False)
    with open(tmp_path / "out" / "tests.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    firsts = [r for r in rows if r["test"] == "0"]
    for phase in ("train", "validation"):
        assert any(int(r["total_bins"]) > int(r["new_bins"]) for r in firsts if r["phase"] == phase)
    summary = run_campaign.evaluate(cfg, tmp_path / "ev", run_campaign.BaselineAgent())
    assert summary["start_bins"]["mean"] == 0                                        # eval: from empty
