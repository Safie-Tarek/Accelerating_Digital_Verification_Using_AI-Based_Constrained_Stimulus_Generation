"""Run the whole evaluation demo, one command after another, and print a comparison table.

Run from the fifo_rl/ folder:
    python -m scripts.run_demo                 # fake FIFO + real Questa + FIFO_test
    python -m scripts.run_demo --fake-only     # only the fake FIFO (seconds)
    python -m scripts.run_demo --questa-only   # only real Questa + FIFO_test (~10-15 min)

Every run writes into a new folder named after the date and time
(runs/campaign/demo_<YYYYmmdd_HHMMSS>/...), so the demo can be run as often as you like: the eval
script never overwrites earlier results, and a new folder means it never has to.

What it runs (the trained models are the documented best ones, docs/results/trial_a2c_without_baseline.md 5.4-5.6):
    fake FIFO, 300 unseen campaigns: constrained random, A2C (3 seeds), DDQN (3 seeds), random agent
    real Questa, the same 10 campaigns for everyone (--seed 0): constrained random, A2C, DDQN (3 seeds each)
    FIFO_test (the original long constrained-random test), last: it needs the Questa library the
    Questa evals compile
"""

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

QUESTA_BIN = "C:/questasim64_2024.1/win64"
A2C = "runs/campaign/a2c_entdecay/decay1500_seed{s}/best.pt"
DDQN = "runs/campaign/ddqn_tune/C_steady_seed{s}/best.pt"
SEEDS = (0, 1, 2)


def eval_cmd(out, agent, seed, n, checkpoint=None, questa=False):
    """Input: output folder, agent kind, seed, campaigns, checkpoint, real Questa or not. Output: argv list."""
    cmd = [sys.executable, "-m", "scripts.run_campaign", "eval", "--agent", agent, "--eval-campaigns", str(n),
           "--reward-mode", "action", "--gamma", "0.99", "--seed", str(seed), "--out", str(out)]
    if checkpoint:
        cmd += ["--checkpoint", checkpoint]
    if questa:
        cmd += ["--launcher", "questa", "--questa-bin", QUESTA_BIN]
    return cmd


def plan(root, stamp, fake, questa):
    """Input: demo folder, time stamp, which parts. Output: list of (label, group, argv, summary path)."""
    steps = []
    if fake:
        steps.append(("fake: constrained random", "fake", eval_cmd(root / "fake_crv", "baseline", 0, 300), root / "fake_crv"))
        for s in SEEDS:
            steps.append((f"fake: A2C seed {s}", "fake", eval_cmd(root / f"fake_a2c_seed{s}", "a2c", s, 300, A2C.format(s=s)),
                          root / f"fake_a2c_seed{s}"))
        for s in SEEDS:
            steps.append((f"fake: DDQN seed {s}", "fake", eval_cmd(root / f"fake_ddqn_seed{s}", "dqn", s, 300, DDQN.format(s=s)),
                          root / f"fake_ddqn_seed{s}"))
        steps.append(("fake: random agent", "fake", eval_cmd(root / "fake_random", "random", 0, 300), root / "fake_random"))
    if questa:
        steps.append(("questa: constrained random", "questa", eval_cmd(root / "questa_crv", "baseline", 0, 10, questa=True),
                      root / "questa_crv"))
        for s in SEEDS:
            steps.append((f"questa: A2C seed {s}", "questa",
                          eval_cmd(root / f"questa_a2c_seed{s}", "a2c", 0, 10, A2C.format(s=s), questa=True),
                          root / f"questa_a2c_seed{s}"))
        for s in SEEDS:
            steps.append((f"questa: DDQN seed {s}", "questa",
                          eval_cmd(root / f"questa_ddqn_seed{s}", "dqn", 0, 10, DDQN.format(s=s), questa=True),
                          root / f"questa_ddqn_seed{s}"))
        name = f"fifo_test_demo_{stamp}"
        steps.append(("questa: FIFO_test (one long CRV run)", "fifo_test",
                      [sys.executable, "-m", "scripts.run_fifo_test", "10", name], Path("runs/questa/tests") / name))
    return steps


def read(group, folder):
    """Input: step group, its output folder. Output: (closed, tests or runs, cycles, wall s) or None."""
    path = Path(folder) / "summary.json"
    if not path.exists():
        return None
    s = json.loads(path.read_text())
    if group == "fifo_test":
        closed = sum(r["bins_final"] == 64 for r in s) / len(s)
        cycles = statistics.fmean(r["cycles_to_64"] for r in s if r["cycles_to_64"])
        return closed, 1.0, cycles, statistics.fmean(r["wall_time"] for r in s)
    tests = (s.get("tests_charged") or s["tests_used"])["mean"]
    return s["closure_rate"], tests, s["cycles_per_campaign"]["mean"], s["wall_time_per_campaign_s"]["mean"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parts = parser.add_mutually_exclusive_group()
    parts.add_argument("--fake-only", action="store_true", help="only the fake FIFO evaluations")
    parts.add_argument("--questa-only", action="store_true", help="only real Questa and FIFO_test")
    args = parser.parse_args(argv)
    missing = [p for p in (A2C, DDQN) for s in SEEDS if not Path(p.format(s=s)).exists()]
    if missing:
        raise SystemExit(f"run from the fifo_rl/ folder; missing checkpoints: {missing}")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    root = Path("runs/campaign") / f"demo_{stamp}"
    steps = plan(root, stamp, fake=not args.questa_only, questa=not args.fake_only)
    print(f"{len(steps)} steps, results in {root}/\n")
    failed = []
    for i, (label, group, cmd, _) in enumerate(steps, 1):
        print(f"[{i}/{len(steps)}] {label}\n    {' '.join(cmd[1:])}", flush=True)
        t0 = time.time()
        if subprocess.run(cmd).returncode != 0:
            failed.append(label)
            print(f"    FAILED ({label}); going on with the next step", flush=True)
        print(f"    ({time.time() - t0:.0f} s)\n", flush=True)

    print("=" * 86)
    print(f"{'':38s}{'closed':>8s}{'tests/runs':>12s}{'cycles':>10s}{'wall s/campaign':>17s}")
    for label, group, _, folder in steps:
        r = read(group, folder)
        if r is None:
            print(f"{label:38s}{'(no result)':>8s}")
            continue
        closed, tests, cycles, wall = r
        wall_txt = f"{wall:17.2f}" if group != "fake" else f"{'-':>17s}"   # fake FIFO wall time is meaningless
        print(f"{label:38s}{100 * closed:7.0f}%{tests:12.2f}{cycles:10.0f}{wall_txt}")
    print("=" * 86)
    print("tests/runs = simulations per campaign (a campaign that does not close counts as 30); "
          "FIFO_test cycles = cycles needed to reach 64/64.\nQuesta wall times vary by 1-2 s between runs: "
          "compare runs and cycles first.")
    if failed:
        print(f"\nFAILED steps: {', '.join(failed)}")
    print(f"\nAll results: {root}/" + (f" and runs/questa/tests/fifo_test_demo_{stamp}/" if not args.fake_only else ""))


if __name__ == "__main__":
    main()
