"""Plan-based campaigns: train DQN / DDQN or A2C on the fake FIFO, evaluate on the fake FIFO or real Questa.

Run from the fifo_rl/ folder:
    python -m scripts.run_campaign train --gamma 0.99 --eps-decay-steps 60000      # DDQN, fake FIFO
    python -m scripts.run_campaign train --agent a2c --reward-mode action --gamma 0.99   # A2C, step 2
    python -m scripts.run_campaign eval --agent a2c --checkpoint runs/campaign/train_a2c_action_seed0/best.pt         --reward-mode action
    python -m scripts.run_campaign eval --agent dqn --checkpoint runs/campaign/train_ddqn_seed0/best.pt
    python -m scripts.run_campaign eval --agent random                              # baseline
    python -m scripts.run_campaign eval --agent dqn --checkpoint <best.pt> --launcher questa --eval-campaigns 3
    python -m scripts.run_campaign train --resume runs/campaign/train_ddqn_seed0/best.pt --seed 10   # go on training
    python -m scripts.run_campaign train --agent a2c --reward-mode action --gamma 0.99 --curriculum-campaigns 1000
    python -m scripts.run_campaign train --agent a2c --reward-mode action --gamma 0.99 --warmup-max-blocks 4
        # varied start coverage: training and validation campaigns start after 0-4 random blocks
        # idea F: BASELINE and RAND50 forbidden for the first 1000 training campaigns, then allowed again

One test = one simulation of a plan of blocks; one campaign = up to campaign_budget tests = one
episode. Seeds: training campaigns use base seed `seed`, the validation inside `train` uses
seed + 1000 (the same campaigns at every evaluation), `eval` uses seed + 2000 (unseen campaigns).

train --resume <checkpoint> goes on training a saved DQN agent instead of a new one (DQN only):
    - the agent's learning settings (RESUMABLE_KEYS) stay as saved, unless given on the command
      line or in a --config file; the network shape (hidden, double) cannot change
    - the replay buffer starts empty (checkpoints hold no buffer): no learning until it holds
      learning_starts transitions
    - epsilon follows the agent's own step count, so a finished schedule stays at eps_end; for a
      fixed amount of exploration give the same --eps-start and --eps-end (e.g. 0.1)
    - the loaded agent is validated before the first training campaign (eval.csv campaign 0), so
      best.pt is only replaced by an agent that scores higher
    - use a new --seed: the campaign numbers start at 0 again, so the old seed replays old campaigns

Writes into --out (default runs/campaign/<mode>_<agent>_seed<seed>/, git-ignored):
    config.yaml       the config actually used
    tests.csv         one row per test: blocks, actions, cycles, new/total bins, reward, passed,
                      simulation / report / wall time (+ epsilon and loss while training; A2C also
                      policy_loss, value_loss and entropy of its last update in that test)
    summary.json      closure rate, tests to close, cycles and wall time per campaign, action counts,
                      random_block_share (share of the chosen blocks that are random_blocks)
    eval.csv          (train) one row per evaluation
    last.pt, best.pt  (train) checkpoints; best = see score(): fewest expected tests (a campaign
                      that does not close counts as the full budget), then fewest cycles
    best_phase1.pt    (train with curriculum_campaigns) the best checkpoint of the first phase, with
    summary_phase1.json   curriculum_blocks still forbidden; best.pt / summary.json then restart, so
                      they only ever hold an agent that may use every block (see train())
With --launcher questa every test keeps its folder (plan.txt, sim.log, coverage.txt) under
<questa_work_dir>/tests/<out name>/.
"""

import argparse
from pathlib import Path

from fifo_rl.agents.a2c import A2CAgent
from fifo_rl.agents.dqn import DQNAgent
from fifo_rl.agents.stub_agent import StubAgent
from fifo_rl.config import add_config_args, config_from_args, explicit_keys
# the code lives in fifo_rl/ since 2026-12-01; these names stay importable from here, so older
# scripts and notebooks (run_campaign.train, run_campaign.summarize, ...) keep working
from fifo_rl.agents.players import BaselineAgent, GreedyWrapper, SampledPlay  # noqa: F401
from fifo_rl.campaign.metrics import (A2C_STATS, EVAL_FIELDS, TEST_FIELDS, random_share,  # noqa: F401
                                      row_for_test, score, summarize)
from fifo_rl.training.block_sets import block_ids, curriculum_ids, forbidden_ids  # noqa: F401
from fifo_rl.training.setup import (EVAL_SEED_OFFSET, FIXED_KEYS, PHASES, RESUMABLE_KEYS,  # noqa: F401
                                    VALIDATION_SEED_OFFSET, eval_agent, make_agent, make_launcher,
                                    make_runner, new_agent, resume_agent, warmup_phases)
from fifo_rl.training.trainer import ent_coef_at, evaluate, play, train  # noqa: F401


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("train", "eval"))
    parser.add_argument("--agent", choices=("dqn", "a2c", "random", "baseline", "stub"), default="dqn",
                        help="dqn = DQNAgent (cfg 'double' picks DQN or DDQN); a2c = A2CAgent (actor-critic); "
                             "random = random block each step; baseline = always BASELINE (constrained random "
                             "70/30/10, full plans); stub = no learning")
    parser.add_argument("--checkpoint", type=Path, default=None, help="eval --agent dqn / a2c: a best.pt / last.pt")
    parser.add_argument("--resume", type=Path, default=None,
                        help="train --agent dqn: go on training this best.pt / last.pt instead of a new agent")
    parser.add_argument("--sample", action="store_true",
                        help="eval --agent a2c: roll the policy's dice instead of always taking the most "
                             "likely block (greedy, the default)")
    parser.add_argument("--launcher", choices=("fake", "questa"), default="fake")
    parser.add_argument("--out", type=Path, default=None, help="default runs/campaign/<mode>_<agent>_seed<seed>")
    add_config_args(parser)
    return parser.parse_args(argv)

def mode_tag(cfg):
    """Input: config. Output: "" for step 1, "_action" for step 2 (kept in folder names)."""
    return "_action" if cfg["reward_mode"] == "action" else ""

def refuse_overwrite(out):
    """Input: an output folder. Output: nothing; stops if it already holds results (never overwrite a run)."""
    if (Path(out) / "summary.json").exists():
        raise SystemExit(f"{out} already holds results: pick another --out (results are never overwritten)")

def main(argv=None):
    args = parse_args(argv)
    cfg = config_from_args(args)
    if args.resume is not None and (args.mode != "train" or args.agent != "dqn"):
        raise SystemExit("--resume goes on training a DQN checkpoint: use it with 'train --agent dqn' "
                         "(an A2C run cannot be resumed)")
    if args.mode == "train":
        if args.agent == "random":
            raise SystemExit("a random agent does not learn: use 'eval --agent random'")
        if args.agent == "stub":
            cls, name = StubAgent, "stub"
        elif args.agent == "a2c":
            cls, name = A2CAgent, "a2c"
        else:
            cls, name = DQNAgent, ("ddqn" if cfg["double"] else "dqn")
        default_out = (f"resume{mode_tag(cfg)}_seed{cfg['seed']}" if args.resume
                       else f"train_{name}{mode_tag(cfg)}_seed{cfg['seed']}")
        out = args.out or Path("runs/campaign") / default_out
        refuse_overwrite(out)
        result = train(cfg, out, cls, args.launcher, resume=args.resume, explicit=explicit_keys(args))
        best = result["best"]
        print(f"\nbest: closes {100 * best['closure_rate']:.0f}%, expected tests {best['tests_charged']['mean']:.2f}"
              f" (budget {cfg['campaign_budget']}), {result['steps']} agent steps; written to {out}/")
    else:
        agent = eval_agent(args.agent, args.checkpoint, cfg, sample=args.sample)
        out = args.out or Path("runs/campaign") / f"eval_{agent.name}{mode_tag(cfg)}_{args.launcher}_seed{cfg['seed']}"
        refuse_overwrite(out)
        s = evaluate(cfg, out, agent, args.launcher)
        to_close = f"{s['tests_to_close']['mean']:.2f}" if s["tests_to_close"] else "-"
        print(f"{agent.name} on {args.launcher}: closes {100 * s['closure_rate']:.0f}% of {s['campaigns']} campaigns, "
              f"tests to close {to_close}, cycles per campaign {s['cycles_per_campaign']['mean']:.1f}, "
              f"wall time per test {s['wall_time_per_test_s']['mean']:.3f} s; written to {out}/")


if __name__ == "__main__":
    main()
