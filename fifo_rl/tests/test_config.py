"""Tests for fifo_rl/config.py and configs/default.yaml."""

import argparse

import pytest

from fifo_rl.config import add_config_args, config_from_args, load_config, save_config


def test_default_config_has_contract_keys():
    cfg = load_config()
    for key in ("hidden", "lr", "gamma", "batch_size", "buffer_capacity", "learning_starts", "train_freq",
                "target_sync", "double", "eps_start", "eps_end", "eps_decay_steps", "eval_every", "seed"):
        assert key in cfg
    assert cfg["hidden"] == [128, 128] and isinstance(cfg["lr"], float) and cfg["double"] is True


def test_cli_overrides_are_typed():
    parser = argparse.ArgumentParser()
    add_config_args(parser)
    cfg = config_from_args(parser.parse_args(["--double", "false", "--seed", "3", "--lr", "3e-4",
                                              "--hidden", "[64, 32]", "--eps-schedule", "exp"]))
    assert cfg["double"] is False and cfg["seed"] == 3 and cfg["lr"] == 3e-4
    assert cfg["hidden"] == [64, 32] and cfg["eps_schedule"] == "exp"
    assert cfg["gamma"] == load_config()["gamma"]  # untouched keys keep the default


def test_config_file_on_top_of_defaults(tmp_path):
    path = tmp_path / "small.yaml"
    path.write_text("n_campaigns: 7\ndouble: false\n")
    cfg = load_config(path, {"seed": 9})
    assert cfg["n_campaigns"] == 7 and cfg["double"] is False and cfg["seed"] == 9
    assert cfg["batch_size"] == 64
    save_config(cfg, tmp_path / "copy.yaml")
    assert load_config(tmp_path / "copy.yaml") == cfg


def test_unknown_keys_rejected(tmp_path):
    path = tmp_path / "typo.yaml"
    path.write_text("gama: 0.5\n")
    with pytest.raises(ValueError, match="gama"):
        load_config(path)
    with pytest.raises(ValueError, match="nope"):
        load_config(overrides={"nope": 1})


# ---------- A2C wiring (Contract F) ----------


def test_default_config_has_the_a2c_keys():
    cfg = load_config()
    assert cfg["a2c_hidden"] == [128, 128] and cfg["a2c_lr"] == pytest.approx(7e-4)
    assert (cfg["a2c_grad_clip"], cfg["vf_coef"], cfg["ent_coef"], cfg["gae_lambda"]) == (0.5, 0.5, 0.01, 0.95)
    assert cfg["a2c_rollout_tests"] == 4 and cfg["a2c_normalize_adv"] is True
    assert (cfg["hidden"], cfg["grad_clip"]) == ([128, 128], 10.0)
    # DQN defaults = tuned setting C (docs/results/trial_a2c_without_baseline.md 5.5)
    assert (cfg["lr"], cfg["train_freq"], cfg["target_sync"], cfg["buffer_capacity"], cfg["eps_decay_steps"]) ==         (pytest.approx(1e-4), 4, 1000, 100000, 80000)
