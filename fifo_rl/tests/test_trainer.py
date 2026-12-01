"""Tests for fifo_rl/training (setup, block sets, trainer) and the scripts/run_campaign.py command line."""

import csv
import json

import numpy as np
import pytest
import torch

from fifo_rl.agents.a2c import A2CAgent
from fifo_rl.agents.dqn import DQNAgent
from fifo_rl.agents.stub_agent import StubAgent
from fifo_rl.campaign.campaign_runner import CampaignRunner
from fifo_rl.config import load_config
from fifo_rl.launchers.fake_launcher import FakeLauncher
from fifo_rl.plan.actions import ACTION_INDEX
from scripts import run_campaign


def small_cfg(**kw):
    return load_config(overrides={"n_campaigns": 4, "eval_every": 2, "eval_campaigns": 3, "campaign_budget": 4,
                                  "buffer_capacity": 100, "eps_decay_steps": 50, **kw})


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def pretrained(tmp_path, **kw):
    """Train a small DQN into tmp_path/pre; return the path of its best.pt."""
    from fifo_rl.agents.dqn import DQNAgent
    cfg = small_cfg(learning_starts=10, batch_size=8, **kw)
    run_campaign.train(cfg, tmp_path / "pre", DQNAgent, verbose=False)
    return tmp_path / "pre" / "best.pt"


def resume_cfg(**kw):
    return small_cfg(learning_starts=10, batch_size=8, seed=7, **kw)


def a2c_small_cfg(**kw):
    return small_cfg(reward_mode="action", gamma=0.99, a2c_hidden=[16, 16], a2c_rollout_tests=1, **kw)


def test_script_train_writes_everything(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "out"
    result = run_campaign.train(small_cfg(), out, StubAgent, verbose=False)
    for name in ("config.yaml", "tests.csv", "eval.csv", "summary.json", "best.pt", "last.pt"):
        assert (out / name).is_file()
    assert len(result["eval"]) == 2
    tests = rows(out / "tests.csv")
    assert {r["phase"] for r in tests} == {"train", "validation"}
    assert all(r["actions"].split()[-1] == "END_TEST" for r in tests)
    summary = json.loads((out / "summary.json").read_text())
    assert set(summary["action_counts"]) == set(ACTION_INDEX)


def test_script_train_with_the_real_dqn(tmp_path, monkeypatch):
    from fifo_rl.agents.dqn import DQNAgent
    monkeypatch.chdir(tmp_path)
    cfg = small_cfg(learning_starts=10, batch_size=8, train_freq=1)
    run_campaign.train(cfg, tmp_path / "out", DQNAgent, verbose=False)
    agent = DQNAgent.load(tmp_path / "out" / "best.pt")
    assert (agent.state_dim, agent.n_actions) == (93, 9)
    assert any(r["loss"] for r in rows(tmp_path / "out" / "tests.csv"))


def test_script_eval_random_baseline(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run_campaign.main(["eval", "--agent", "random", "--eval-campaigns", "3", "--campaign-budget", "6",
                       "--out", str(tmp_path / "ev")])
    summary = json.loads((tmp_path / "ev" / "summary.json").read_text())
    assert summary["agent"] == "random" and summary["campaigns"] == 3 and summary["launcher"] == "fake"
    assert summary["cycles_per_campaign"]["mean"] > 0


def test_script_eval_dqn_needs_a_checkpoint(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit):
        run_campaign.main(["eval", "--agent", "dqn", "--out", str(tmp_path / "ev")])


# ---------- train --resume ----------


def test_resume_goes_on_training_the_saved_agent(tmp_path, monkeypatch):
    from fifo_rl.agents.dqn import DQNAgent
    monkeypatch.chdir(tmp_path)
    ckpt = pretrained(tmp_path)
    steps_before = DQNAgent.load(ckpt).steps
    run_campaign.train(resume_cfg(), tmp_path / "res", DQNAgent, verbose=False, resume=ckpt)
    evals = rows(tmp_path / "res" / "eval.csv")
    assert [r["campaign"] for r in evals] == ["0", "2", "4"]  # validated before training, then as usual
    assert int(evals[0]["step"]) == steps_before
    assert DQNAgent.load(tmp_path / "res" / "last.pt").steps > steps_before
    summary = json.loads((tmp_path / "res" / "summary.json").read_text())
    assert summary["resumed_from"] == str(ckpt) and summary["resumed_at_step"] == steps_before


def test_resume_keeps_the_saved_settings_unless_given(tmp_path, monkeypatch):
    import yaml
    monkeypatch.chdir(tmp_path)
    ckpt = pretrained(tmp_path, lr=5e-4, gamma=0.8, buffer_capacity=64)
    agent = run_campaign.resume_agent(ckpt, resume_cfg(), 93, 9)  # defaults lr 1e-3, gamma 0.9: not given
    assert agent.cfg["lr"] == 5e-4 and agent.cfg["gamma"] == 0.8 and agent.buffer.capacity == 64
    assert agent.optimizer.param_groups[0]["lr"] == 5e-4
    agent = run_campaign.resume_agent(ckpt, resume_cfg(lr=1e-5), 93, 9, explicit={"lr"})
    assert agent.cfg["lr"] == 1e-5 and agent.optimizer.param_groups[0]["lr"] == 1e-5
    assert agent.cfg["gamma"] == 0.8
    assert len(agent.buffer) == 0 and agent.epsilon_schedule is not None
    from fifo_rl.agents.dqn import DQNAgent
    run_campaign.train(resume_cfg(), tmp_path / "res", DQNAgent, verbose=False, resume=ckpt)
    saved = yaml.safe_load((tmp_path / "res" / "config.yaml").read_text())
    assert saved["lr"] == 5e-4 and saved["gamma"] == 0.8  # config.yaml shows what was used


def test_resume_with_a_fixed_epsilon(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ckpt = pretrained(tmp_path)
    agent = run_campaign.resume_agent(ckpt, resume_cfg(eps_start=0.1, eps_end=0.1), 93, 9,
                                      explicit={"eps_start", "eps_end"})
    assert agent.epsilon == pytest.approx(0.1)


def test_resume_rejects_a_checkpoint_of_another_size(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ckpt = pretrained(tmp_path)
    with pytest.raises(SystemExit, match="87"):
        run_campaign.resume_agent(ckpt, resume_cfg(), 87, 22)  # the old 22-action design


def test_resume_cannot_change_the_network_shape(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ckpt = pretrained(tmp_path)
    with pytest.raises(SystemExit, match="hidden"):
        run_campaign.resume_agent(ckpt, resume_cfg(hidden=[64]), 93, 9, explicit={"hidden"})
    run_campaign.resume_agent(ckpt, resume_cfg(), 93, 9, explicit={"hidden"})  # same shape given: fine


def test_resume_keeps_the_loaded_agent_when_nothing_beats_it(tmp_path, monkeypatch):
    import torch
    from fifo_rl.agents.dqn import DQNAgent
    monkeypatch.chdir(tmp_path)
    ckpt = pretrained(tmp_path)
    scores = iter(range(0, -100, -1))  # every validation scores lower than the one before
    monkeypatch.setattr("fifo_rl.training.trainer.score", lambda summary: (next(scores),))
    run_campaign.train(resume_cfg(), tmp_path / "res", DQNAgent, verbose=False, resume=ckpt)
    assert [r["best"] for r in rows(tmp_path / "res" / "eval.csv")] == ["1", "0", "0"]
    loaded, kept = DQNAgent.load(ckpt), DQNAgent.load(tmp_path / "res" / "best.pt")
    assert kept.steps == loaded.steps
    for key, value in loaded.online.state_dict().items():
        assert torch.equal(kept.online.state_dict()[key], value)


def test_resume_refuses_to_write_into_the_checkpoint_folder(tmp_path, monkeypatch):
    from fifo_rl.agents.dqn import DQNAgent
    monkeypatch.chdir(tmp_path)
    ckpt = pretrained(tmp_path)
    with pytest.raises(SystemExit, match="choose a new folder"):
        run_campaign.train(resume_cfg(), ckpt.parent, DQNAgent, verbose=False, resume=ckpt)


@pytest.mark.parametrize("argv", [["train", "--agent", "stub"], ["train", "--agent", "a2c"],
                                  ["eval", "--agent", "dqn", "--checkpoint", "x.pt"]])
def test_resume_needs_train_with_the_dqn(tmp_path, monkeypatch, argv):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="--resume"):
        run_campaign.main(argv + ["--resume", "x.pt", "--out", str(tmp_path / "out")])


def test_script_resume_from_the_command_line(tmp_path, monkeypatch):
    from fifo_rl.agents.dqn import DQNAgent
    monkeypatch.chdir(tmp_path)
    ckpt = pretrained(tmp_path, lr=5e-4)
    run_campaign.main(["train", "--resume", str(ckpt), "--seed", "7", "--lr", "2e-4", "--n-campaigns", "2",
                       "--eval-every", "2", "--eval-campaigns", "2", "--campaign-budget", "4",
                       "--out", str(tmp_path / "res")])
    agent = DQNAgent.load(tmp_path / "res" / "last.pt")
    assert agent.cfg["lr"] == 2e-4  # given on the command line
    assert agent.cfg["learning_starts"] == 10 and agent.cfg["batch_size"] == 8  # kept from the checkpoint


# ---------- A2C wiring (Contract F) ----------


def test_a2c_is_asked_to_learn_after_every_block_whatever_train_freq(tmp_path, monkeypatch):
    """train_freq is for the DQN; A2C decides itself (after whole tests), so the runner must ask it
    after every block, or an update could fall in the middle of a test."""
    from fifo_rl.agents.a2c import A2CAgent
    monkeypatch.chdir(tmp_path)
    seen = []
    real = CampaignRunner.run_campaign

    def spy(self, agent, train=False, train_freq=1, on_test=None):
        if train:
            seen.append((agent.name, train_freq))
        return real(self, agent, train=train, train_freq=train_freq, on_test=on_test)

    monkeypatch.setattr(CampaignRunner, "run_campaign", spy)
    run_campaign.train(a2c_small_cfg(train_freq=4, n_campaigns=2), tmp_path / "a2c", A2CAgent, verbose=False)
    run_campaign.train(small_cfg(train_freq=4, n_campaigns=2, learning_starts=10, batch_size=8), tmp_path / "dqn",
                       DQNAgent, verbose=False)
    assert {f for n, f in seen if n == "a2c"} == {1} and {f for n, f in seen if n == "ddqn"} == {4}


def test_script_train_with_the_a2c_logs_its_losses(tmp_path, monkeypatch):
    from fifo_rl.agents.a2c import A2CAgent
    monkeypatch.chdir(tmp_path)
    run_campaign.train(a2c_small_cfg(), tmp_path / "out", A2CAgent, verbose=False)
    agent = A2CAgent.load(tmp_path / "out" / "best.pt")
    assert (agent.state_dim, agent.n_actions) == (93, 9) and agent.updates > 0
    train_rows = [r for r in rows(tmp_path / "out" / "tests.csv") if r["phase"] == "train"]
    assert all(r["epsilon"] == "0.0" for r in train_rows)
    updated = [r for r in train_rows if r["loss"]]
    assert updated and all(r["policy_loss"] and r["value_loss"] and r["entropy"] for r in updated)
    assert all(not r["entropy"] for r in train_rows if not r["loss"])  # stats only on tests with an update
    assert all(r["tests_charged_mean"] for r in rows(tmp_path / "out" / "eval.csv"))


def test_script_train_and_eval_a2c_from_the_command_line(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    common = ["--reward-mode", "action", "--gamma", "0.99", "--a2c-hidden", "[16,16]", "--campaign-budget", "4"]
    run_campaign.main(["train", "--agent", "a2c", "--n-campaigns", "2", "--eval-every", "2",
                       "--eval-campaigns", "2", "--out", str(tmp_path / "tr")] + common)
    assert json.loads((tmp_path / "tr" / "summary.json").read_text())["agent"] == "a2c"
    run_campaign.main(["eval", "--agent", "a2c", "--checkpoint", str(tmp_path / "tr" / "best.pt"),
                       "--eval-campaigns", "3", "--out", str(tmp_path / "ev")] + common)
    summary = json.loads((tmp_path / "ev" / "summary.json").read_text())
    assert summary["agent"] == "a2c" and summary["campaigns"] == 3 and summary["tests_charged"]["mean"] > 0
    for out in ("s1", "s2"):  # sampled play: its own name, and the same seed replays the same blocks
        run_campaign.main(["eval", "--agent", "a2c", "--sample", "--checkpoint", str(tmp_path / "tr" / "best.pt"),
                           "--eval-campaigns", "3", "--out", str(tmp_path / out)] + common)
    assert json.loads((tmp_path / "s1" / "summary.json").read_text())["agent"] == "a2c_sampled"
    assert [r["actions"] for r in rows(tmp_path / "s1" / "tests.csv")] ==         [r["actions"] for r in rows(tmp_path / "s2" / "tests.csv")]
    with pytest.raises(SystemExit, match="--sample"):
        run_campaign.main(["eval", "--agent", "random", "--sample", "--out", str(tmp_path / "x")])


def test_eval_a2c_needs_an_a2c_checkpoint(tmp_path, monkeypatch):
    from fifo_rl.agents.dqn import DQNAgent
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="a2c"):
        run_campaign.main(["eval", "--agent", "a2c", "--out", str(tmp_path / "ev")])
    run_campaign.train(small_cfg(learning_starts=10, batch_size=8), tmp_path / "dqn", DQNAgent, verbose=False)
    with pytest.raises(ValueError, match="not an A2C"):
        run_campaign.eval_agent("a2c", tmp_path / "dqn" / "best.pt", small_cfg())


# ---------- random block cost (random_block_cost / random_blocks) ----------


def test_script_logs_random_block_share(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run_campaign.main(["eval", "--agent", "baseline", "--eval-campaigns", "2", "--campaign-budget", "4",
                       "--out", str(tmp_path / "ev")])
    summary = json.loads((tmp_path / "ev" / "summary.json").read_text())
    assert summary["random_block_share"] == 1.0  # always BASELINE
    assert all(r["n_random_blocks"] == r["n_blocks"] for r in rows(tmp_path / "ev" / "tests.csv"))
    run_campaign.train(small_cfg(), tmp_path / "tr", StubAgent, verbose=False)
    assert all(r["random_block_share"] for r in rows(tmp_path / "tr" / "eval.csv"))


# ---------- runner + script ----------


def test_script_train_action_mode_logs_block_rewards(tmp_path, monkeypatch):
    from fifo_rl.agents.stub_agent import StubAgent
    monkeypatch.chdir(tmp_path)
    run_campaign.train(small_cfg(reward_mode="action"), tmp_path / "out", StubAgent, verbose=False)
    tests = rows(tmp_path / "out" / "tests.csv")
    assert {r["reward_mode"] for r in tests} == {"action"}
    assert all(len(r["block_new_bins"].split()) == int(r["n_blocks"]) for r in tests)
    assert json.loads((tmp_path / "out" / "summary.json").read_text())["reward_mode"] == "action"


def test_script_never_overwrites_results(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    args = ["eval", "--agent", "random", "--eval-campaigns", "2", "--out", str(tmp_path / "ev")]
    run_campaign.main(args)
    with pytest.raises(SystemExit, match="never overwritten"):
        run_campaign.main(args)


BASELINE, RAND50 = ACTION_INDEX["BASELINE"], ACTION_INDEX["RAND50"]


RANDOM_IDS = (BASELINE, RAND50)


def curriculum_small_cfg(**kw):
    """forbidden_blocks [] here: these tests check the curriculum's phases on all 9 blocks (the
    project default forbids BASELINE, see test_default_forbids_baseline)."""
    return load_config(overrides={"n_campaigns": 8, "eval_every": 2, "eval_campaigns": 3, "campaign_budget": 4,
                                  "reward_mode": "action", "gamma": 0.99, "a2c_hidden": [16, 16],
                                  "forbidden_blocks": [], **kw})


# ---------- the two training phases ----------


def test_training_forbids_the_blocks_only_in_the_first_phase(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "out"
    run_campaign.train(curriculum_small_cfg(curriculum_campaigns=4), out, A2CAgent, verbose=False)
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
    run_campaign.train(curriculum_small_cfg(n_campaigns=4, curriculum_campaigns=4), out, A2CAgent, verbose=False)
    assert all(r["n_random_blocks"] == "0" for r in rows(out / "tests.csv"))
    assert A2CAgent.load(out / "best.pt").forbidden == tuple(sorted(RANDOM_IDS))
    assert not (out / "best_phase1.pt").exists()


def test_forbidden_blocks_stay_forbidden_in_both_phases(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "out"
    reset_traffic = ACTION_INDEX["RESET_TRAFFIC"]
    run_campaign.train(curriculum_small_cfg(curriculum_campaigns=4, forbidden_blocks=["RESET_TRAFFIC"]), out, A2CAgent,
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
    run_campaign.train(curriculum_small_cfg(n_campaigns=2, forbidden_blocks=["BASELINE", "RAND50"]), out, A2CAgent, verbose=False)
    assert all(r["n_random_blocks"] == "0" for r in rows(out / "tests.csv"))
    assert A2CAgent.load(out / "best.pt").forbidden == tuple(sorted(RANDOM_IDS))
    assert not (out / "best_phase1.pt").exists()


def test_forbidden_blocks_need_a2c_and_real_names(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delattr(StubAgent, "set_forbidden")   # an agent that cannot mask blocks
    with pytest.raises(SystemExit, match="a2c"):
        run_campaign.train(curriculum_small_cfg(forbidden_blocks=["RESET"]), tmp_path / "stub", StubAgent, verbose=False)
    with pytest.raises(SystemExit, match="forbidden_blocks"):
        run_campaign.forbidden_ids(curriculum_small_cfg(forbidden_blocks=["END_TEST"]))
    assert run_campaign.forbidden_ids(curriculum_small_cfg()) == ()


def test_curriculum_needs_a2c_and_real_block_names(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delattr(StubAgent, "set_forbidden")   # an agent that cannot mask blocks
    with pytest.raises(SystemExit, match="a2c"):
        run_campaign.train(curriculum_small_cfg(curriculum_campaigns=2), tmp_path / "stub", StubAgent, verbose=False)
    for names in (["END_TEST"], ["NOPE"], []):
        with pytest.raises(SystemExit, match="curriculum_blocks"):
            run_campaign.curriculum_ids(curriculum_small_cfg(curriculum_campaigns=2, curriculum_blocks=names))
    assert run_campaign.curriculum_ids(curriculum_small_cfg()) == ()                       # off by default


# ---------- BASELINE is not one of the agent's actions (default, 2026-11-30) ----------


def test_default_forbids_baseline():
    assert run_campaign.forbidden_ids(load_config()) == (ACTION_INDEX["BASELINE"],)


@pytest.mark.parametrize("double", [True, False])
def test_dqn_never_plays_a_forbidden_block(tmp_path, monkeypatch, double):
    """Default config (BASELINE forbidden): never played in training (exploration included) or
    validation, saved in the checkpoint, and a loaded agent keeps it."""
    from fifo_rl.agents.dqn import DQNAgent
    monkeypatch.chdir(tmp_path)
    cfg = load_config(overrides={"n_campaigns": 4, "eval_every": 2, "eval_campaigns": 3, "campaign_budget": 4,
                                 "learning_starts": 10, "batch_size": 8, "eps_decay_steps": 10_000,
                                 "double": double})
    run_campaign.train(cfg, tmp_path / "out", DQNAgent, verbose=False)
    tests = rows(tmp_path / "out" / "tests.csv")
    assert tests and not any("BASELINE" in r["actions"] for r in tests)
    assert any(r["loss"] for r in tests)                                         # it did learn
    baseline = ACTION_INDEX["BASELINE"]
    agent = DQNAgent.load(tmp_path / "out" / "best.pt")
    assert agent.forbidden == (baseline,)
    states = np.random.default_rng(0).random((50, agent.state_dim), dtype=np.float32)
    assert all(agent.act(s, greedy=True) != baseline for s in states)


# ---------- entropy decay ----------


def test_ent_coef_schedule():
    cfg = load_config(overrides={"ent_coef": 0.01, "ent_coef_end": 0.0, "ent_decay_campaigns": 100})
    assert [run_campaign.ent_coef_at(cfg, c) for c in (0, 50, 100, 500)] == pytest.approx([0.01, 0.005, 0.0, 0.0])
    default = load_config()
    assert default["ent_decay_campaigns"] == 1500 and default["ent_coef_end"] == 0.0     # on by default (§5.4)
    off = load_config(overrides={"ent_decay_campaigns": 0})
    assert run_campaign.ent_coef_at(off, 2000) == off["ent_coef"]                         # 0 = constant bonus


def test_training_lowers_the_entropy_bonus(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "out"
    run_campaign.train(curriculum_small_cfg(n_campaigns=6, a2c_rollout_tests=1, ent_coef=0.02, ent_coef_end=0.0,
                                 ent_decay_campaigns=4), out, A2CAgent, verbose=False)
    used = {int(r["campaign"]): float(r["ent_coef"]) for r in rows(out / "tests.csv")
            if r["phase"] == "train" and r["ent_coef"]}
    assert used[0] == pytest.approx(0.02) and used[2] == pytest.approx(0.01) and used[5] == pytest.approx(0.0)
    assert A2CAgent.load(out / "last.pt").ent_coef == pytest.approx(0.0)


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
