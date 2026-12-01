# Docs

Code and how to run it: [`../fifo_rl/README.md`](../fifo_rl/README.md).

## design/: how the system works

| File | What it covers |
|---|---|
| [fifo_walkthrough.md](design/fifo_walkthrough.md) | The FIFO UVM testbench, explained for the AI team |
| [fifo_agent_context.md](design/fifo_agent_context.md) | Technical context of the RL agent: design decisions and status log |
| [fifo_rl_architecture_v2.md](design/fifo_rl_architecture_v2.md) | Target architecture (campaign controller, PPO-style) |
| [fifo_rl_class_diagram.md](design/fifo_rl_class_diagram.md) | Class diagram of the code |
| [questa_flow_step1.md](design/questa_flow_step1.md) | How a plan goes through Questa (plan file, simulation, coverage report) |

## results/: experiments, oldest first

| File | What it covers |
|---|---|
| [fifo_rl_finetune_results.md](results/fifo_rl_finetune_results.md) | DDQN fine-tuning rounds (9 blocks, step 1) |
| [step1_vs_step2_report.md](results/step1_vs_step2_report.md) | Per-test reward (step 1) vs per-block reward (step 2), DDQN |
| [step2_questa_per_action.md](results/step2_questa_per_action.md) | Step 2 on real Questa: per-block coverage instances |
| [random_vs_step1_vs_step2.md](results/random_vs_step1_vs_step2.md) | Random agent vs step 1 vs step 2, fake FIFO and Questa |
| [a2c_vs_ddqn_results.md](results/a2c_vs_ddqn_results.md) | First A2C results vs step-2 DDQN (9 blocks) |
| [trial_a2c_without_baseline.md](results/trial_a2c_without_baseline.md) | A2C without the random blocks (8 and 7 blocks), entropy decay, random-block cost, novelty bonus, tuned DDQN vs A2C on 8 blocks with a Questa check |
| [a2c_curriculum_masking.md](results/a2c_curriculum_masking.md) | Curriculum masking (F): random blocks hidden first, allowed later (**the current best A2C result**: 1 Questa run, 77 cycles) |

## verification/: from the verification team

| File | What it is |
|---|---|
| [README_FIFO_UVM.md](verification/README_FIFO_UVM.md) | The FIFO UVM environment (`../src codes/`) |
| `FIFO Plan.xlsx` | The verification plan (coverage, the FIFO_4 constrained-random recipe) |

## archive/: outdated

| File | Why it is here |
|---|---|
| [fifo_team_plan.md](archive/fifo_team_plan.md) | The October 2026 work split for the first, single-action design (22 actions), removed from the code on 2026-12-01 |
| [a2c_curriculum_masking_full.md](archive/a2c_curriculum_masking_full.md) | Full version of the curriculum doc (every table), before it was shortened on 2026-12-01 |
| [trial_a2c_without_baseline_full.md](archive/trial_a2c_without_baseline_full.md) | Full version of the trial doc (per-seed tables, run folders, original scripts), before it was shortened on 2026-12-01 |
