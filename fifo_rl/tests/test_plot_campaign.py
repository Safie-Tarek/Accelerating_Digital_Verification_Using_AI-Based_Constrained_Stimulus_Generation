"""Tests for scripts/plot_campaign.py."""

from fifo_rl.config import load_config
from scripts import run_campaign


def small_cfg(**kw):
    return load_config(overrides={"n_campaigns": 4, "eval_every": 2, "eval_campaigns": 3, "campaign_budget": 4,
                                  "buffer_capacity": 100, "eps_decay_steps": 50, **kw})


def a2c_small_cfg(**kw):
    return small_cfg(reward_mode="action", gamma=0.99, a2c_hidden=[16, 16], a2c_rollout_tests=1, **kw)


# ---------- the shared checkpoint-selection rule ----------


def test_plot_campaign_draws_the_a2c_run(tmp_path, monkeypatch):
    from fifo_rl.agents.a2c import A2CAgent
    from scripts import plot_campaign
    monkeypatch.chdir(tmp_path)
    for seed in (0, 1):
        run_campaign.train(a2c_small_cfg(seed=seed), tmp_path / f"a2c{seed}", A2CAgent, verbose=False)
    plot_campaign.main([str(tmp_path / "a2c0"), str(tmp_path / "a2c1"), "--out", str(tmp_path / "plots")])
    assert (tmp_path / "plots" / "validation.png").is_file() and (tmp_path / "plots" / "a2c_losses.png").is_file()
