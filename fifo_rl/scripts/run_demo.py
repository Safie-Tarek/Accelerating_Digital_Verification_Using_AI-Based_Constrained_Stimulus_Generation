"""Run the whole evaluation demo, one command after another, and print a comparison table.

Run from the fifo_rl/ folder:
    python -m scripts.run_demo                 # fake FIFO + real Questa + FIFO_test
    python -m scripts.run_demo --fake-only     # only the fake FIFO (seconds)
    python -m scripts.run_demo --questa-only   # only real Questa + FIFO_test (~10-15 min)
    python -m scripts.run_demo --questa-bin "D:/tools/questasim64_2024.1/win64"   # Questa installed elsewhere

The Questa tools (vsim.exe) are looked for in C:/questasim64_2024.1/win64 unless --questa-bin says
otherwise. When vsim.exe is not there the Questa part is skipped with a message (--questa-only stops).

Every run writes into a new folder named after the date and time
(runs/campaign/demo_<YYYYmmdd_HHMMSS>/...), so the demo can be run as often as you like: the eval
script never overwrites earlier results, and a new folder means it never has to.

What it runs (the trained models are the documented best ones):
    A2C            8 blocks (BASELINE forbidden), entropy decay: docs/results/trial_a2c_without_baseline.md
    A2C curriculum BASELINE and RAND50 hidden for the first 3000 of 5000 campaigns, then every block
                   allowed (Mohamed's idea F): docs/results/a2c_curriculum_masking.md
    DDQN           tuned setting C, 8 blocks
    fake FIFO, 300 unseen campaigns: constrained random, the three agents (3 seeds each), random agent
    real Questa, the same 10 campaigns for everyone (--seed 0): constrained random, the three agents (3 seeds each)
    FIFO_test (the original long constrained-random test), last: it needs the Questa library the
    Questa evals compile
An agent whose checkpoints are missing (e.g. the curriculum models before they are copied or
trained) is skipped with a message; the rest of the demo still runs.
"""

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_QUESTA_BIN = "C:/questasim64_2024.1/win64"
A2C = "checkpoints/a2c_8blocks_entdecay/seed{s}/best.pt"
DDQN = "checkpoints/ddqn_8blocks_C/seed{s}/best.pt"
CURRICULUM = "checkpoints/a2c_curriculum_F3000/seed{s}/best.pt"
SEEDS = (0, 1, 2)
# label, agent kind, checkpoint pattern
AGENTS = (("A2C", "a2c", A2C), ("A2C curriculum", "a2c", CURRICULUM), ("DDQN", "dqn", DDQN))


def finished(checkpoint):
    """Input: a best.pt path. Output: True when it exists and its training run is over.
    Logic:  a run still training already has a best.pt (in a curriculum's first phase even one that
            was never allowed every block), so when the folder holds config.yaml and eval.csv the last
            validation must be at n_campaigns. A folder with only best.pt (copied from a teammate)
            is taken as finished."""
    ckpt = Path(checkpoint)
    if not ckpt.exists():
        return False
    cfg, ev = ckpt.parent / "config.yaml", ckpt.parent / "eval.csv"
    if not (cfg.exists() and ev.exists()):
        return True
    n = next((int(line.split(":")[1]) for line in cfg.read_text().splitlines() if line.startswith("n_campaigns:")), None)
    last = ev.read_text().strip().splitlines()[-1].split(",")[0]
    return n is not None and last.isdigit() and int(last) >= n


def available(pattern):
    """Input: a checkpoint pattern. Output: True when the finished checkpoints of all seeds exist."""
    return all(finished(pattern.format(s=s)) for s in SEEDS)


def eval_cmd(out, agent, seed, n, checkpoint=None, questa_bin=None):
    """Input: output folder, agent kind, seed, campaigns, checkpoint, Questa tools folder (None = fake FIFO).
    Output: argv list."""
    cmd = [sys.executable, "-m", "scripts.run_campaign", "eval", "--agent", agent, "--eval-campaigns", str(n),
           "--reward-mode", "action", "--gamma", "0.99", "--seed", str(seed), "--out", str(out)]
    if checkpoint:
        cmd += ["--checkpoint", checkpoint]
    if questa_bin:
        cmd += ["--launcher", "questa", "--questa-bin", questa_bin]
    return cmd


def plan(root, stamp, fake, questa_bin):
    """Input: demo folder, time stamp, fake part or not, Questa tools folder (None = no Questa part).
    Output: list of (label, group, argv, summary path)."""
    steps = []
    if fake:
        steps.append(("fake: constrained random", "fake", eval_cmd(root / "fake_crv", "baseline", 0, 300), root / "fake_crv"))
        for label, kind, pattern in AGENTS:
            if not available(pattern):
                continue
            tag = label.lower().replace(" ", "_")
            for s in SEEDS:
                steps.append((f"fake: {label} seed {s}", "fake",
                              eval_cmd(root / f"fake_{tag}_seed{s}", kind, s, 300, pattern.format(s=s)),
                              root / f"fake_{tag}_seed{s}"))
        steps.append(("fake: random agent", "fake", eval_cmd(root / "fake_random", "random", 0, 300), root / "fake_random"))
    if questa_bin:
        steps.append(("questa: constrained random", "questa", eval_cmd(root / "questa_crv", "baseline", 0, 10, questa_bin=questa_bin),
                      root / "questa_crv"))
        for label, kind, pattern in AGENTS:
            if not available(pattern):
                continue
            tag = label.lower().replace(" ", "_")
            for s in SEEDS:
                steps.append((f"questa: {label} seed {s}", "questa",
                              eval_cmd(root / f"questa_{tag}_seed{s}", kind, 0, 10, pattern.format(s=s), questa_bin=questa_bin),
                              root / f"questa_{tag}_seed{s}"))
        name = f"fifo_test_demo_{stamp}"
        steps.append(("questa: FIFO_test (one long CRV run)", "fifo_test",
                      [sys.executable, "-m", "scripts.run_fifo_test", "10", name, "--questa-bin", questa_bin], Path("runs/questa/tests") / name))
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
    parser.add_argument("--questa-bin", default=DEFAULT_QUESTA_BIN,
                        help=f"folder with the Questa tools, vsim.exe (default {DEFAULT_QUESTA_BIN})")
    args = parser.parse_args(argv)
    if not Path("scripts/run_campaign.py").exists():
        raise SystemExit("run from the fifo_rl/ folder: python -m scripts.run_demo")
    questa_bin = None if args.fake_only else args.questa_bin
    if questa_bin and not (Path(questa_bin) / "vsim.exe").exists():
        msg = f"no vsim.exe in {questa_bin}: give the Questa folder with --questa-bin"
        if args.questa_only:
            raise SystemExit(msg)
        print(f"note: skipping the Questa part: {msg}")
        questa_bin = None
    for label, _, pattern in AGENTS:
        if not available(pattern):
            print(f"note: skipping {label}: no finished checkpoints at {pattern.format(s='{0,1,2}')}")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    root = Path("runs/campaign") / f"demo_{stamp}"
    steps = plan(root, stamp, fake=not args.questa_only, questa_bin=questa_bin)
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
    print(f"\nAll results: {root}/" + (f" and runs/questa/tests/fifo_test_demo_{stamp}/" if questa_bin else ""))


if __name__ == "__main__":
    main()
