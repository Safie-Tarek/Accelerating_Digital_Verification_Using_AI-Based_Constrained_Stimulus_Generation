"""Training and evaluation on campaigns (what `scripts/run_campaign.py train / eval` run).

    train(cfg, out, agent_cls, ...)    train, validate every eval_every campaigns, keep best.pt / last.pt
    evaluate(cfg, out, agent, ...)     play eval_campaigns unseen campaigns without learning
"""

import csv
import json
from pathlib import Path

from fifo_rl.agents.a2c import A2CAgent
from fifo_rl.agents.players import GreedyWrapper
from fifo_rl.campaign.metrics import EVAL_FIELDS, TEST_FIELDS, row_for_test, score, summarize
from fifo_rl.config import save_config
from fifo_rl.training.block_sets import curriculum_ids, forbidden_ids
from fifo_rl.training.setup import (EVAL_SEED_OFFSET, FIXED_KEYS, RESUMABLE_KEYS, VALIDATION_SEED_OFFSET,
                                    make_launcher, make_runner, new_agent, resume_agent)


def play(runner, agent, n_campaigns, writer, phase, agent_name, random_names=()):
    """Input: runner, agent, number of campaigns, a csv writer, phase and agent names, the random
           block names (for the log). Output: list of CampaignResult (no learning; the agent plays as given).
    """
    results = []
    for _ in range(n_campaigns):
        results.append(runner.run_campaign(agent, on_test=lambda s, tr, ls: writer.writerow(
            row_for_test(phase, agent_name, s, random_names=random_names))))
    return results

def ent_coef_at(cfg, campaign):
    """Entropy decay (A2C).

    Input:  the config, the number of training campaigns done.
    Output: the entropy bonus for the next campaign.
    Logic:  linear from ent_coef to ent_coef_end over the first ent_decay_campaigns campaigns, then
            ent_coef_end; ent_decay_campaigns 0 = off (ent_coef all the way).
    """
    start, end, n = cfg["ent_coef"], cfg.get("ent_coef_end", cfg["ent_coef"]), cfg.get("ent_decay_campaigns", 0)
    if not n:
        return start
    if start < 0 or end < 0:
        raise SystemExit(f"ent_coef and ent_coef_end must be >= 0, got {start} and {end}")
    return start + (end - start) * min(campaign / n, 1.0)

def train(cfg, out, agent_cls, launcher_kind="fake", verbose=True, resume=None, explicit=()):
    """Train on campaigns; greedy validation every eval_every campaigns.

    Input:  cfg, output folder, agent class (DQNAgent, A2CAgent or StubAgent), launcher kind, verbose;
            resume, a checkpoint to go on training (then agent_cls is not used); explicit, the
            config keys the user gave (see resume_agent).
    Output: dict with the best summary, the number of agent steps and the eval rows.
    Logic:  a resumed agent is validated once before the first training campaign (campaign 0), so
            best.pt never gets an agent that scores lower than the one loaded.
            Curriculum (idea F, A2C only; curriculum_campaigns > 0): curriculum_blocks are forbidden
            for the first curriculum_campaigns campaigns (their validations too), then allowed. At
            the switch best.pt / summary.json are kept as best_phase1.pt / summary_phase1.json and
            the best score restarts: the final best.pt is chosen only among agents that may use
            every block, so it never is a checkpoint that was not allowed to play BASELINE.
            forbidden_blocks (A2C and DQN/DDQN; default [BASELINE]) are masked during the whole
            training, in both phases, and saved in the checkpoint: the agent's block set.
    """
    out = Path(out)
    if resume is not None and Path(resume).resolve().parent == out.resolve():
        raise SystemExit(f"--out {out} holds the checkpoint being resumed; choose a new folder")
    out.mkdir(parents=True, exist_ok=True)
    launcher = make_launcher(launcher_kind, cfg)
    runner = make_runner(cfg, launcher, f"{out.name}_train", 0, phase="train")
    if resume is None:
        agent = new_agent(agent_cls, cfg, runner.state_size, runner.n_actions)
        resumed = {}
    else:
        agent = resume_agent(resume, cfg, runner.state_size, runner.n_actions, explicit)
        cfg = {**cfg, **{k: agent.cfg[k] for k in RESUMABLE_KEYS + FIXED_KEYS}}  # config.yaml = what is used
        resumed = {"resumed_from": str(resume), "resumed_at_step": agent.steps}
    phase1, always = curriculum_ids(cfg), forbidden_ids(cfg)
    if phase1 or always:
        if not hasattr(agent, "set_forbidden"):
            raise SystemExit(f"curriculum_campaigns / forbidden_blocks: agent {agent.name!r} cannot mask blocks "
                             "(use --agent a2c or dqn, or --forbidden-blocks [])")
        agent.set_forbidden(phase1 + always)
    save_config(cfg, out / "config.yaml")
    best, best_summary, eval_rows = None, None, []
    randoms = tuple(cfg["random_blocks"] or ())
    # A2C decides itself when to learn (after a2c_rollout_tests whole tests): it is asked after every
    # block, so an update never falls in the middle of a test. train_freq is for the DQN.
    learn_every = 1 if isinstance(agent, A2CAgent) else cfg["train_freq"]
    with open(out / "tests.csv", "w", newline="") as f_tests, open(out / "eval.csv", "w", newline="") as f_eval:
        tests_writer = csv.DictWriter(f_tests, fieldnames=TEST_FIELDS)
        eval_writer = csv.DictWriter(f_eval, fieldnames=EVAL_FIELDS)
        tests_writer.writeheader()
        eval_writer.writeheader()

        def validate(campaign):
            """Input: campaigns trained so far. Output: nothing; validates, saves, logs one eval row."""
            nonlocal best, best_summary
            val_runner = make_runner(cfg, launcher, f"{out.name}_val", VALIDATION_SEED_OFFSET, phase="validation")
            summary = summarize(play(val_runner, GreedyWrapper(agent), cfg["eval_campaigns"],
                                     tests_writer, "validation", agent.name, randoms),
                                cfg["campaign_budget"], randoms)
            is_best = best is None or score(summary) > best
            if is_best:
                best, best_summary = score(summary), summary
                agent.save(out / "best.pt")
                (out / "summary.json").write_text(json.dumps(
                    {"agent": agent.name, "reward_mode": cfg["reward_mode"], "seed": cfg["seed"],
                         "campaign": campaign, **resumed, **summary}, indent=1))
            agent.save(out / "last.pt")
            row = {"campaign": campaign, "step": agent.steps, "epsilon": round(agent.epsilon, 4),
                   "closure_rate": summary["closure_rate"],
                   "tests_used_mean": summary["tests_used"]["mean"],
                   "tests_to_close_mean": summary["tests_to_close"]["mean"] if summary["tests_to_close"] else "",
                   "tests_charged_mean": summary["tests_charged"]["mean"],
                   "cycles_per_campaign_mean": summary["cycles_per_campaign"]["mean"],
                   "return_mean": summary["return"]["mean"],
                   "random_block_share": round(summary["random_block_share"], 4), "best": int(is_best)}
            eval_writer.writerow(row)
            f_eval.flush()
            f_tests.flush()
            eval_rows.append(row)
            if verbose:
                print(f"campaign {campaign:5d}  step {agent.steps:7d}  eps {agent.epsilon:.3f}  "
                      f"closes {100 * row['closure_rate']:3.0f}%  tests {row['tests_charged_mean']:5.2f}  "
                      f"cycles {row['cycles_per_campaign_mean']:6.1f}" + ("  *best" if is_best else ""))

        if resume is not None:
            validate(0)  # the score a resumed run has to beat
        for campaign in range(cfg["n_campaigns"]):
            if phase1 and campaign == cfg["curriculum_campaigns"]:
                agent.set_forbidden(always)   # phase 2: every block allowed again, except forbidden_blocks
                for name, keep in (("best.pt", "best_phase1.pt"), ("summary.json", "summary_phase1.json")):
                    if (out / name).exists():
                        (out / name).replace(out / keep)
                best, best_summary = None, None
                if verbose:
                    print(f"campaign {campaign:5d}  curriculum over: {', '.join(cfg['curriculum_blocks'])} allowed again")
            if cfg.get("ent_decay_campaigns") and hasattr(agent, "set_ent_coef"):
                agent.set_ent_coef(ent_coef_at(cfg, campaign))   # entropy decay (A2C)
            runner.run_campaign(agent, train=True, train_freq=learn_every, on_test=lambda s, tr, ls: (
                tests_writer.writerow(row_for_test("train", agent.name, s, agent.epsilon, ls,
                                                   getattr(agent, "last_stats", None) if ls else None,
                                                   randoms))))
            if (campaign + 1) % cfg["eval_every"] == 0 or campaign + 1 == cfg["n_campaigns"]:
                validate(campaign + 1)
    return {"best": best_summary, "steps": agent.steps, "eval": eval_rows}

def evaluate(cfg, out, agent, launcher_kind="fake"):
    """Play eval_campaigns unseen campaigns without learning.

    Input:  cfg, output folder, the agent (already greedy-wrapped if it learns), launcher kind.
    Output: the summary dict (also written to summary.json).
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out / "config.yaml")
    runner = make_runner(cfg, make_launcher(launcher_kind, cfg), out.name, EVAL_SEED_OFFSET, phase="eval")
    with open(out / "tests.csv", "w", newline="") as f_tests:
        writer = csv.DictWriter(f_tests, fieldnames=TEST_FIELDS)
        writer.writeheader()
        randoms = tuple(cfg["random_blocks"] or ())
        summary = summarize(play(runner, agent, cfg["eval_campaigns"], writer, "eval", agent.name, randoms),
                            cfg["campaign_budget"], randoms)
    summary = {"agent": agent.name, "launcher": launcher_kind, "reward_mode": cfg["reward_mode"], "seed": cfg["seed"],
               **summary}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary
