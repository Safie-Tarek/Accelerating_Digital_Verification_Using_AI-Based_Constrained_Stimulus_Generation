"""Tests for idea F, curriculum masking: forbidden blocks in A2CAgent and the two training phases."""

import csv
import json

import numpy as np
import pytest
import torch

from fifo_rl.agents.a2c import A2CAgent, legal_mask
from fifo_rl.agents.stub_agent import StubAgent
from fifo_rl.config import load_config
from fifo_rl.plan.actions import ACTION_INDEX, END_TEST_ID, N_ACTIONS
from scripts import run_campaign

STATE_DIM = 93
BASELINE, RAND50 = ACTION_INDEX["BASELINE"], ACTION_INDEX["RAND50"]
RANDOM_IDS = (BASELINE, RAND50)


def a2c_cfg(**kw):
    return {"gamma": 0.99, "a2c_hidden": [16, 16], "a2c_lr": 7e-4, "a2c_grad_clip": 0.5, "vf_coef": 0.5,
            "ent_coef": 0.01, "gae_lambda": 0.95, "a2c_rollout_tests": 4, "a2c_normalize_adv": True, **kw}


def state(position=0.0):
    s = np.zeros(STATE_DIM, dtype=np.float32)
    s[-2], s[-1] = position, 1.0
    return s


# ---------- the mask ----------

def test_forbidden_blocks_are_masked_in_every_open_state():
    mask = legal_mask(np.stack([state(0.0), state(0.5), state(1.0)]), N_ACTIONS, forbidden=RANDOM_IDS)
    for row in mask[:2]:
        assert not row[BASELINE] and not row[RAND50] and row.sum() == N_ACTIONS - 2
    assert mask[2].tolist() == [i == END_TEST_ID for i in range(N_ACTIONS)]      # full plan: only END_TEST


def test_nothing_forbidden_is_the_old_mask():
    states = np.stack([state(0.0), state(1.0)])
    assert (legal_mask(states, N_ACTIONS, forbidden=()) == legal_mask(states, N_ACTIONS)).all()


def test_end_test_can_never_be_forbidden():
    with pytest.raises(ValueError, match="END_TEST"):
        legal_mask(state(), N_ACTIONS, forbidden=(END_TEST_ID,))
    with pytest.raises(ValueError, match="END_TEST"):
        A2CAgent(STATE_DIM, N_ACTIONS, a2c_cfg()).set_forbidden((END_TEST_ID,))
    with pytest.raises(ValueError, match="0..8"):
        A2CAgent(STATE_DIM, N_ACTIONS, a2c_cfg()).set_forbidden((9,))


# ---------- the agent ----------

def test_forbidden_blocks_get_probability_zero_and_are_never_chosen():
    agent = A2CAgent(STATE_DIM, N_ACTIONS, a2c_cfg(), seed=1)
    agent.set_forbidden(RANDOM_IDS)
    probs = agent.probabilities(state())
    assert probs[BASELINE] == 0.0 and probs[RAND50] == 0.0 and probs.sum() == pytest.approx(1.0)
    picks = {agent.act(state()) for _ in range(2000)}
    assert not picks & set(RANDOM_IDS) and len(picks) == N_ACTIONS - 2
    agent.set_forbidden(())
    assert agent.probabilities(state())[BASELINE] > 0


def test_learning_with_forbidden_blocks_leaves_their_scores_untouched():
    """Masked blocks get no gradient through their own output weights (the last layer's rows)."""
    agent = A2CAgent(STATE_DIM, N_ACTIONS, a2c_cfg(ent_coef=0.0), seed=2)
    agent.set_forbidden(RANDOM_IDS)
    last = list(agent.actor.parameters())[-2]                       # weight of the output layer (9 x hidden)
    before = last.detach().clone()
    rng = np.random.default_rng(0)
    for t in range(12):
        a = END_TEST_ID if t % 3 == 2 else ACTION_INDEX["WRITE"]
        agent.observe(state(t % 3 / 10), a, float(rng.normal()), state(), t == 11)
    assert agent.learn() is not None and np.isfinite(agent.last_stats["policy_loss"])
    changed = (last.detach() - before).abs().sum(dim=1)
    assert changed[BASELINE] == 0 and changed[RAND50] == 0 and changed[ACTION_INDEX["WRITE"]] > 0


def test_checkpoint_keeps_the_forbidden_blocks(tmp_path):
    agent = A2CAgent(STATE_DIM, N_ACTIONS, a2c_cfg(), seed=3)
    agent.set_forbidden(RANDOM_IDS)
    agent.save(tmp_path / "a.pt")
    loaded = A2CAgent.load(tmp_path / "a.pt")
    assert loaded.forbidden == tuple(sorted(RANDOM_IDS))
    assert loaded.probabilities(state()) == pytest.approx(agent.probabilities(state()))


def test_checkpoint_from_before_the_curriculum_loads_with_nothing_forbidden(tmp_path):
    agent = A2CAgent(STATE_DIM, N_ACTIONS, a2c_cfg(), seed=3)
    agent.save(tmp_path / "a.pt")
    data = torch.load(tmp_path / "a.pt", weights_only=True)
    del data["forbidden"]
    torch.save(data, tmp_path / "old.pt")
    assert A2CAgent.load(tmp_path / "old.pt").forbidden == ()


# ---------- the two training phases ----------

def small_cfg(**kw):
    return load_config(overrides={"n_campaigns": 8, "eval_every": 2, "eval_campaigns": 3, "campaign_budget": 4,
                                  "reward_mode": "action", "gamma": 0.99, "a2c_hidden": [16, 16], **kw})


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_training_forbids_the_blocks_only_in_the_first_phase(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "out"
    run_campaign.train(small_cfg(curriculum_campaigns=4), out, A2CAgent, verbose=False)
    tests = rows(out / "tests.csv")
    phase1 = [r for r in tests if r["phase"] == "train" and int(r["campaign"]) < 4]
    phase2 = [r for r in tests if r["phase"] == "train" and int(r["campaign"]) >= 4]
    assert phase1 and all(r["n_random_blocks"] == "0" for r in phase1)
    assert sum(int(r["n_random_blocks"]) for r in phase2) > 0                    # allowed again
    # the validations written before the first phase-2 training test (after campaigns 2 and 4) are masked
    switch = next(i for i, r in enumerate(tests) if r["phase"] == "train" and int(r["campaign"]) == 4)
    val1 = [r for r in tests[:switch] if r["phase"] == "validation"]
    assert val1 and all(r["n_random_blocks"] == "0" for r in val1)

    assert A2CAgent.load(out / "best_phase1.pt").forbidden == tuple(sorted(RANDOM_IDS))
    assert A2CAgent.load(out / "best.pt").forbidden == ()                        # final best: everything allowed
    assert A2CAgent.load(out / "last.pt").forbidden == ()
    assert json.loads((out / "summary_phase1.json").read_text())["campaign"] <= 4
    assert json.loads((out / "summary.json").read_text())["campaign"] > 4
    ev = rows(out / "eval.csv")
    assert [int(r["campaign"]) for r in ev] == [2, 4, 6, 8]
    assert ev[0]["best"] == "1" and ev[2]["best"] == "1"                          # the best restarts at the switch


def test_curriculum_longer_than_training_keeps_the_blocks_forbidden(tmp_path, monkeypatch):
    """curriculum_campaigns >= n_campaigns = Jana's trial 2 (blocks forbidden all the way)."""
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "out"
    run_campaign.train(small_cfg(n_campaigns=4, curriculum_campaigns=4), out, A2CAgent, verbose=False)
    assert all(r["n_random_blocks"] == "0" for r in rows(out / "tests.csv"))
    assert A2CAgent.load(out / "best.pt").forbidden == tuple(sorted(RANDOM_IDS))
    assert not (out / "best_phase1.pt").exists()


def test_forbidden_blocks_stay_forbidden_in_both_phases(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "out"
    reset_traffic = ACTION_INDEX["RESET_TRAFFIC"]
    run_campaign.train(small_cfg(curriculum_campaigns=4, forbidden_blocks=["RESET_TRAFFIC"]), out, A2CAgent,
                       verbose=False)
    tests = rows(out / "tests.csv")
    assert not any("RESET_TRAFFIC" in r["actions"] for r in tests)                # never played, train or validation
    assert sum(int(r["n_random_blocks"]) for r in tests if r["phase"] == "train" and int(r["campaign"]) >= 4) > 0
    assert A2CAgent.load(out / "best_phase1.pt").forbidden == tuple(sorted(RANDOM_IDS + (reset_traffic,)))
    assert A2CAgent.load(out / "best.pt").forbidden == (reset_traffic,)
    assert A2CAgent.load(out / "last.pt").forbidden == (reset_traffic,)


def test_forbidden_blocks_without_a_curriculum(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "out"
    run_campaign.train(small_cfg(n_campaigns=2, forbidden_blocks=["BASELINE", "RAND50"]), out, A2CAgent, verbose=False)
    assert all(r["n_random_blocks"] == "0" for r in rows(out / "tests.csv"))
    assert A2CAgent.load(out / "best.pt").forbidden == tuple(sorted(RANDOM_IDS))
    assert not (out / "best_phase1.pt").exists()


def test_forbidden_blocks_need_a2c_and_real_names(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="a2c"):
        run_campaign.train(small_cfg(forbidden_blocks=["RESET"]), tmp_path / "stub", StubAgent, verbose=False)
    with pytest.raises(SystemExit, match="forbidden_blocks"):
        run_campaign.forbidden_ids(small_cfg(forbidden_blocks=["END_TEST"]))
    assert run_campaign.forbidden_ids(small_cfg()) == ()


def test_curriculum_needs_a2c_and_real_block_names(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="a2c"):
        run_campaign.train(small_cfg(curriculum_campaigns=2), tmp_path / "stub", StubAgent, verbose=False)
    for names in (["END_TEST"], ["NOPE"], []):
        with pytest.raises(SystemExit, match="curriculum_blocks"):
            run_campaign.curriculum_ids(small_cfg(curriculum_campaigns=2, curriculum_blocks=names))
    assert run_campaign.curriculum_ids(small_cfg()) == ()                       # off by default
