# fifo_rl

RL agents (A2C, DQN / DDQN) for the FIFO testbench in `../src codes/`. The agent writes a **plan** of stimulus
blocks, one simulation (fake FIFO or real Questa) runs the plan, and the coverage report is the feedback.

The first, single-action design (22 actions, one simulation per action: `fifo_rl/actions.py`, `state.py`,
`envs/`, `backends/`, `scripts/train.py`, `evaluate.py`, `plot.py`) was removed on 2026-12-01; it is in the git
history before that date, and its results are in `../docs/archive/` and the older files of `../docs/results/`.

| File | What it is |
|---|---|
| `fifo_rl/dut/coverage_model.py` | The 64 coverage bins of `cg_FIFO`, in one fixed order (`BIN_NAMES`, `BIN_INDEX`, `N_BINS`) |
| `fifo_rl/dut/fake_fifo.py` | Python copy of the FIFO + monitor sampling: cycle list → 64-bin hits (used by the fake launcher) |
| `fifo_rl/reward.py` | `compute_reward`: (new bins − 1 + 10 on the test that closes 64/64) / 64; settings in `RewardConfig` |
| `fifo_rl/agents/random_agent.py` | `RandomAgent`: a random block every step (baseline) |
| `fifo_rl/agents/replay_buffer.py` | `ReplayBuffer`: numpy ring buffer, `push` / `sample(B) -> Batch` (Contract E) |
| `fifo_rl/agents/schedules.py` | ε schedules: `LinearEpsilon`, `ExpEpsilon`, `make_schedule(cfg)` |
| `fifo_rl/agents/networks.py` | `QNetwork`: MLP state → one score per action (93 → 128 → 128 → 9 by default) |
| `fifo_rl/agents/dqn.py` | `DQNAgent`: ε-greedy `act`, `observe`, `learn` (DQN or DDQN target, Huber loss, target net), forbidden blocks, `save` / `load` |
| `fifo_rl/agents/a2c.py` | `A2CAgent` (Contract F): actor + critic (two `QNetwork`s), legality mask, `act`, `observe`, `learn` (GAE, policy + value + entropy loss), `save` / `load`; see "A2C agent" below |
| `fifo_rl/agents/rollout_buffer.py` | `RolloutBuffer` (on-policy memory of the last whole tests) and `compute_gae` (advantages and returns) |
| `fifo_rl/agents/stub_agent.py` | `StubAgent`: the agent interface without learning, for tests and plumbing checks |
| `fifo_rl/agents/players.py` | Players that do not learn: `GreedyWrapper` (a learning agent without exploring), `SampledPlay` (A2C by its dice), `BaselineAgent` (always `BASELINE` = constrained random) |
| `fifo_rl/questa/report_parser.py` | `hits_vector(report_text)`: Questa coverage report → 64 true/false flags, one per bin |
| `configs/default.yaml`, `fifo_rl/config.py` | All settings; `load_config`, CLI overrides (`--double false`) |
| `tests/` | pytest tests for all of the above |
| `tests/fixtures/` | 4 real Questa reports used by the tests |

The report must be created with `vcover report -cvg -details -nocompactcrossbins run.ucdb > report.txt`.

## Setup (WSL Ubuntu)

```bash
python3 -m venv ~/venvs/fifo_rl
source ~/venvs/fifo_rl/bin/activate
cd fifo_rl
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU-only PyTorch, before the line below
pip install -e ".[test]"     # the fifo_rl package (editable) + its dependencies + pytest
pytest -q
```

- Install the CPU build of PyTorch first: a plain `pip install torch` on Linux downloads the much larger GPU build.
- `pip install -e .` makes `import fifo_rl` work from any folder. Keep it **editable** (`-e`): `fifo_rl/config.py` reads `configs/default.yaml` next to the source.
- `requirements.txt` still works (`pip install -r requirements.txt`) if you prefer not to install the package.
- The scripts are run from this folder: `python -m scripts.run_campaign ...`.

## Plan-based campaigns

One test = **one simulation of a plan** of several blocks (no reset between blocks, the FIFO keeps its level);
one campaign = up to `campaign_budget` tests = one episode. The agent picks one block per step (9 blocks,
93-number state). Step 1 = one coverage report per test, so the test's coverage reward goes to its `END_TEST` step;
step 2 (`--reward-mode action`) rewards each block for the bins it hit first. Design and reasons:
`../docs/design/fifo_agent_context.md` (STATUS 2026-10-27).

| File | What it is |
|---|---|
| `fifo_rl/plan/actions.py` | The 9 blocks (`RESET`, `IDLE`, `WRITE`, `READ`, `WRITE_READ`, `RAND50`, `RESET_TRAFFIC`, `BASELINE`, `END_TEST`) |
| `fifo_rl/plan/stimulus_plan.py` | `PlannedAction` (idx, action, state when chosen), `StimulusPlan` (one test's blocks) |
| `fifo_rl/plan/state_encoder.py` | `StateEncoder`: 64 covered bins + last 3 blocks one-hot + plan position + tests left = 93 |
| `fifo_rl/plan/plan_builder.py` | `PlanBuilder`: asks the agent for blocks until `END_TEST` (or the plan is full) |
| `fifo_rl/plan/plan_file.py` | `TextPlanWriter` / `read_plan`: the plan file the UVM test reads with `+PLAN_FILE=` |
| `fifo_rl/launchers/` | `FakeLauncher` (Python FIFO) and `QuestaLauncher` (vsim + vcover); both write `result.txt` / `coverage.txt` |
| `fifo_rl/questa/result_parser.py` | `ResultParser`: pass / errors from `result.txt`, else from the UVM summary in the log |
| `fifo_rl/campaign/` | `RewardAttributor`, `CampaignStore`, `TrajectoryBuilder`, `CampaignRunner` (the loop) |
| `fifo_rl/campaign/metrics.py` | The CSV columns, `summarize` (closure, tests, cycles, ...) and `score`, the one checkpoint-selection rule |
| `fifo_rl/training/setup.py` | Builds launchers, runners and agents from the config; resumes a DQN; picks the eval player |
| `fifo_rl/training/block_sets.py` | Which blocks are forbidden (`forbidden_blocks`, the curriculum's first phase) |
| `fifo_rl/training/trainer.py` | `train` (training loop, validation, `best.pt` / `last.pt`, entropy schedule) and `evaluate` |
| `scripts/run_campaign.py` | The command line: `train` / `eval` on campaigns (the code is in `fifo_rl/training`) |
| `scripts/plot_campaign.py` | Validation curves (expected tests, closure) of several training runs, mean and range over seeds; A2C losses and entropy |

```bash
python -m scripts.run_campaign train --gamma 0.99 --eps-decay-steps 80000           # DDQN on the fake FIFO
python -m scripts.run_campaign eval --agent random                                   # baseline
python -m scripts.run_campaign eval --agent dqn --checkpoint runs/campaign/train_ddqn_seed0/best.pt
python -m scripts.run_campaign eval --agent dqn --checkpoint <best.pt> --launcher questa --eval-campaigns 3
```

**DQN / DDQN defaults = the tuned "steady" setting** (since 2026-12-01): `lr` 1e-4, `train_freq` 4, `target_sync` 1000, `buffer_capacity` 100000, `eps_decay_steps` 80000.
- Chosen from 5 settings on the 8 blocks because it is the only one that stopped DDQN's collapses (`../docs/results/trial_a2c_without_baseline.md` §5.5).
- Results before that date used `lr` 1e-3, `train_freq` 1, `target_sync` 200, buffer 10000, ε decay 30000; give them on the command line to reproduce those.
- `train_freq` only applies to the DQN: A2C is asked after every block and learns after whole tests.
- `gamma` (0.9) and `reward_mode` (`test`) are shared with A2C and unchanged: the plan-based runs use `--gamma 0.99 --reward-mode action`.

**`BASELINE` is not one of the agent's actions** (`forbidden_blocks: [BASELINE]` in `configs/default.yaml`, team decision 2026-11-30).
- `BASELINE` is the constrained-random recipe (70/30/10, FIFO_4) that the agents are compared against (`eval --agent baseline`). An agent that may pick it can simply copy constrained random, which is what A2C did with all 9 blocks. So by default the agents (A2C and DQN/DDQN) choose from the other 8 blocks; `RAND50` stays, as a basic random-traffic block.
- The forbidden blocks are masked everywhere:
  - A2C: probability 0, through its legality mask.
  - DQN/DDQN: never the greedy choice, never drawn in ε-exploration, never the next action in the learning target.
- They are saved in the checkpoint, so `eval` plays a checkpoint with the block set it was trained with. Checkpoints from before this change load with nothing forbidden.
- Give `--forbidden-blocks []` for the old 9-block set (results before 2026-11-30), or e.g. `--forbidden-blocks [BASELINE,RAND50]` for a smaller one.
- No cost on random blocks by default (`random_block_cost: 0`): a cost changes the goal and could hurt on a DUT where random traffic is needed (`../docs/results/trial_a2c_without_baseline.md` §9.4).

**Cost on the random blocks** (`random_block_cost`, `random_blocks` in `configs/default.yaml`).
- Each time the agent picks one of `random_blocks` (default `BASELINE` and `RAND50`, the constrained-random blocks), that block's reward is lowered by `random_block_cost` bins (× `scale`). The cost is charged in `RewardAttributor`, next to `cycle_cost`, for step 1 and step 2.
- Default 0: rewards are exactly as before.
- The blocks stay allowed, so the agent decides by itself whether random traffic is worth the price.
- `tests.csv` has `n_random_blocks` per test, and `eval.csv` / `summary.json` have `random_block_share`, the share of the chosen blocks that are random.
- Background and results: `../docs/results/trial_a2c_without_baseline.md` §9.

```bash
python -m scripts.run_campaign train --agent a2c --reward-mode action --gamma 0.99 --random-block-cost 0.5
```

**Curriculum masking (idea F; written for A2C, DQN/DDQN can mask too)** (`curriculum_campaigns`, `curriculum_blocks` in `configs/default.yaml`).
- For the first `curriculum_campaigns` training campaigns, the blocks in `curriculum_blocks` (default `BASELINE`, `RAND50`) are forbidden. They are masked in acting and in learning, with A2C's legality mask (`A2CAgent.set_forbidden`), and in that phase's validations too.
- After that they are allowed again. The agent first learns directed plans, then decides by itself whether random traffic still helps.
- At the switch, the first phase's best checkpoint is kept as `best_phase1.pt` / `summary_phase1.json`, and the best score restarts. So `best.pt` is always an agent that may use every block.
- The forbidden blocks are saved in each checkpoint, so `eval` plays a checkpoint with the mask it was trained with.
- `curriculum_campaigns` ≥ `n_campaigns` keeps the blocks forbidden all the way (Jana's trial 2, `../docs/results/trial_a2c_without_baseline.md` §6).
- Default 0: off, and training is exactly as before.

```bash
python -m scripts.run_campaign train --agent a2c --reward-mode action --gamma 0.99 \
    --n-campaigns 5000 --curriculum-campaigns 3000
```

**Varied start coverage** (`warmup_max_blocks`, `warmup_blocks`, `warmup_phases`).
- Campaigns of the phases in `warmup_phases` (default training and validation) start after a warm-up of 0 to `warmup_max_blocks` blocks, each drawn at random from `warmup_blocks` (default all 8).
- The warm-up's bins count as covered. It is not a test: no budget, no reward, no transition, no cycles.
- The agent then learns from many different starting situations instead of only the empty start. With validation included, `best.pt` is chosen on varied starts too.
- Add `eval` to `warmup_phases` to test an agent's robustness.
- Default 0: off, and training is exactly as before. Results: `../docs/results/a2c_curriculum_masking.md` §7.4.

```bash
python -m scripts.run_campaign train --agent a2c --reward-mode action --gamma 0.99 \
    --n-campaigns 5000 --curriculum-campaigns 3000 --warmup-max-blocks 4
```

Phase 1 must last long enough for the directed plan to be found (1,600–2,500 campaigns on the FIFO). With 1,000 the agent fell back to `BASELINE`. Results: `../docs/results/a2c_curriculum_masking.md`.

**Go on training a saved agent** instead of starting from a new one:

```bash
python -m scripts.run_campaign train --resume runs/campaign/long_same_seed1/best.pt --seed 10 \
    --eps-start 0.1 --eps-end 0.1 --n-campaigns 1000 --eval-campaigns 100 --out runs/campaign/resume_seed10
```

- The networks, optimizer and step counters come from the checkpoint. The learning settings (`lr`, `gamma`, `target_sync`, `buffer_capacity`, `eps_*`, …) also stay as saved, unless you give them on the command line. `hidden` and `double` cannot change.
- The replay buffer starts empty, because checkpoints do not store it. The agent does not learn until it holds `learning_starts` transitions.
- ε follows the agent's own step count, so a finished schedule stays at `eps_end`. Give the same `--eps-start` and `--eps-end` for a fixed amount of exploration.
- The loaded agent is validated first (campaign 0 in `eval.csv`), so `best.pt` is only replaced by an agent that scores higher. `summary.json` records `resumed_from` and `resumed_at_step`.
- Use a new `--seed`, because campaign numbers start at 0 again. Validation scores from different seeds are not comparable, so compare checkpoints with `eval` on the same `--seed`.

`--launcher questa` compiles `tb_rl/rl_files.list` once into `questa_work_dir`: the unchanged `../src codes/` files plus
the AI team's stand-in plan test (`tb_rl/FIFO_rl_pkg.sv`: `FIFO_plan_sequence`, `FIFO_rl_test`; `tb_rl/FIFO_rl_top.sv`),
until the verification team delivers its own. Tool folder, suffix and paths are the `questa_*` keys in
`configs/default.yaml`. Every test keeps `plan.txt`, `sim.log`, `result.txt`, `coverage.txt` under
`<questa_work_dir>/tests/<out name>/`. Check that the fake FIFO still equals Questa bin for bin (~30 s):

```bash
FIFO_RL_QUESTA=1 pytest -q tests/test_questa_real.py
```

## A2C agent (actor-critic, plan-based campaigns)

A second learning agent for the same game as the DQN: the same 9 blocks, the same 93-number state and the same campaigns.
It plugs into `CampaignRunner` like `DQNAgent` does, with no change to the runner, launchers or reward.

- **Actor:** `QNetwork(93, a2c_hidden, 9)`. The softmax of its scores is the policy π, the probability of each block.
- **Critic:** `QNetwork(93, a2c_hidden, 1)`. It gives V(s), its guess of the reward still to come.
- **Advantage:** A = how much better a block did than the critic expected. One update raises π for blocks with A > 0 and lowers it for blocks with A < 0, while V moves toward what really came back.
- **Exploration:** the agent samples from π, and an entropy bonus keeps π spread out. There is no ε, so `agent.epsilon` is always 0.0.
- **On-policy:** `learn()` returns `None` until the rollout holds `a2c_rollout_tests` whole tests (each ends with `END_TEST`) or the campaign ended. So an update never falls in the middle of a test, and the data always comes from the current policy.
- **Legality mask:** in a full plan (`state[-2] == 1.0`), `PlanBuilder` adds `END_TEST` itself. The mask allows only `END_TEST` there, so π(END_TEST) = 1 and the actor learns nothing from a choice it did not make. No other block is ever masked.

**Contract F** (agreed by Mohamed and Jana):

```python
agent = A2CAgent(state_dim=93, n_actions=9, cfg=cfg, seed=0)
agent.name -> "a2c";  agent.steps;  agent.updates;  agent.epsilon -> 0.0
agent.act(state, greedy=False) -> int      # greedy=True: most likely block (GreedyWrapper uses it)
agent.observe(s, a, r, s2, done)           # what CampaignRunner passes for every transition
agent.learn() -> float | None              # None until whole tests are stored, then one update
agent.last_stats -> {"policy_loss", "value_loss", "entropy", "n_transitions"}
agent.save(path);  A2CAgent.load(path)     # one file; load refuses a DQN checkpoint
```

**Config keys it reads.** Every key must also exist in `configs/default.yaml`, because `config.py` rejects unknown keys.

| Key | Value | Meaning |
|---|---|---|
| `gamma` | 0.99 (give `--gamma 0.99`; the file's 0.9 is for the old 22-action DQN) | discount, shared with the DQN |
| `a2c_hidden` | `[128, 128]` | hidden layers of the actor and of the critic |
| `a2c_lr` | 7e-4 | Adam learning rate (one optimizer for both networks) |
| `a2c_grad_clip` | 0.5 | gradient norm limit per update |
| `vf_coef` | 0.5 | weight of the critic's loss |
| `ent_coef` | 0.01 | weight of the entropy bonus (at the start, when entropy decay is on) |
| `ent_coef_end` | 0.0 | entropy decay: the bonus at the end of the decay |
| `ent_decay_campaigns` | 1500 | entropy decay: training campaigns to go linearly from `ent_coef` to `ent_coef_end` (0 = off, constant bonus, as before 2026-11-30) |
| `gae_lambda` | 0.95 | GAE λ (1.0 = plain discounted return) |
| `a2c_rollout_tests` | 4 | whole tests per update |
| `a2c_normalize_adv` | true | normalize advantages (only in rollouts of 8 or more transitions) |

**Entropy decay** (`ent_decay_campaigns` > 0).
- **The problem it fixes:** with a constant entropy bonus, the policy stays spread out. A block that every plan needs once (`RESET_TRAFFIC`, for the 3 reset-only bins) can end up as the *second* choice at every position, at ~30%.
  - Sampled play still rolls it almost every test, so it closes coverage.
  - Greedy play (validation, evaluation) never picks it, so it gets stuck at 61/64. Greedy validation then jumps between 0% and 100% while the agent barely changes (`../docs/results/trial_a2c_without_baseline.md` §5.1).
- **What it does:** the bonus falls linearly from `ent_coef` to `ent_coef_end` over the first `ent_decay_campaigns` training campaigns. The agent explores first, then commits to its plan, so the greedy plan is the plan it really plays.
- **How:** `train()` sets it before each campaign (`A2CAgent.set_ent_coef`). The value is logged per training test (`tests.csv` column `ent_coef`) and saved in the checkpoint.

**Novelty bonus** (`novelty_beta` > 0; off by default, an experiment).
- **What it does:** each chosen block adds `novelty_beta / sqrt(N)` to the reward A2C learns from. N counts how often the same (position in the plan, last `novelty_history` blocks, block) was chosen. Rare block orders earn more, so the agent tries them.
- **Schedule:** `novelty_beta` falls to 0 over `novelty_decay_campaigns` (default 1500).
- **What it leaves alone:** a forced `END_TEST` earns no bonus, and the logged coverage reward is unchanged. The mean bonus per update is logged (`tests.csv` column `novelty_bonus`).
- **Result: it did not work here.** With `BASELINE` allowed, the agents went back to constrained random once the bonus was gone, and exploration never found the directed plan (`../docs/trial_a2c_without_baseline.md` §5.8).

**Running it** (`scripts/run_campaign.py`, from `fifo_rl/`):

```bash
# train on the fake FIFO (step-2 reward)
python -m scripts.run_campaign train --agent a2c --reward-mode action --gamma 0.99 --seed 0 \
       --out runs/campaign/a2c_s2_seed0
# evaluate greedily (most likely block) on 300 unseen fake campaigns
python -m scripts.run_campaign eval --agent a2c --checkpoint runs/campaign/a2c_s2_seed0/best.pt \
       --eval-campaigns 300 --reward-mode action --out runs/campaign/evalfake_a2c_s2_seed0
# the same, rolling the policy's dice (sampled play; reseeded from the eval seed, so repeatable)
python -m scripts.run_campaign eval --agent a2c --sample --checkpoint runs/campaign/a2c_s2_seed0/best.pt \
       --eval-campaigns 300 --reward-mode action --out runs/campaign/evalfake_a2c_s2_seed0_sampled
# real Questa (10 campaigns)
python -m scripts.run_campaign eval --agent a2c --checkpoint runs/campaign/a2c_s2_seed0/best.pt \
       --launcher questa --questa-bin C:/questasim64_2024.1/win64 --eval-campaigns 10 \
       --reward-mode action --out runs/campaign/evalq_a2c_s2_seed0
# validation curves and A2C losses of several runs
python -m scripts.plot_campaign runs/campaign/a2c_s2_seed* --out runs/campaign/a2c_plots
```

- `--agent a2c` builds `A2CAgent(state_size, n_actions, cfg, seed)` directly (no replay buffer or ε schedule).
- `eval --agent a2c` loads the checkpoint with `A2CAgent.load` (a DQN checkpoint is refused) and plays it through `GreedyWrapper`, or by sampling with `--sample`.
- `--resume` is refused for A2C (it only knows how to resume a DQN).
- `tests.csv` has three more columns, `policy_loss`, `value_loss` and `entropy`: the agent's `last_stats` after the last update in that test (empty for tests without an update, and for the DQN).

**Checkpoint selection (both agents).** `best.pt` is the validation with the fewest **expected tests**, where a campaign that does not close counts as the full `campaign_budget`, then the fewest cycles (`score()` in `run_campaign.py`).
The old rule ranked closure rate first, so one more closed campaign out of 50 beat an agent twice as fast (`../docs/results/fifo_rl_finetune_results.md`).
`eval.csv` and `summary.json` have the number as `tests_charged`, and the training printout's `tests` column shows it.
DDQN checkpoints trained before this change were picked by the old rule.

**Full results** (3 seeds × 3,000 campaigns, fake FIFO and Questa, vs step-2 DDQN): `../docs/results/a2c_vs_ddqn_results.md`.

**First results** (fake FIFO, 2026-11-26):
- Set-up: scratch script with the `run_campaign` protocol, step-2 reward, γ 0.99, 3 seeds × 1,000 campaigns.
- `best.pt` was evaluated greedily on the 200 unseen campaigns of seed + 2000, the same set the step-2 DDQN results use.

| Agent | Closed | Tests per campaign | Cycles per campaign |
|---|---|---|---|
| Random block each step | 98.5% | 8.86 | 459 |
| **A2C** (seeds 0 / 1 / 2) | **100%** | **1.81** (1.77 / 1.74 / 1.92) | **327** (320 / 315 / 347) |
| Constrained random in plans (always `BASELINE`) | 100% | 1.77 | 320 |
| Step-2 DDQN (`docs/results/random_vs_step1_vs_step2.md`) | 100% | 2.14 ± 0.44 | 260 ± 60 |

What the results show:
- A2C learns in 200–400 campaigns, and 1,000 campaigns take 1–2 minutes on CPU.
- With `ent_coef 0.01` no seed collapsed later on: its final weights were as good as its best ones.
- **But every seed settled on `BASELINE` ×10**, which is constrained random inside a plan. So it matches CRV in tests and cycles, and it does not find the ordered 9-block plan that closes in 1 test.
- `ent_coef` 0.05 and 0.1 gave the same plan and less stable training (one seed's last weights fell to 48% closure).
- The reward charges nothing for cycles (`cycle_cost: 0`), so nothing pushes toward short, ordered plans. Changing that is a team decision about the shared reward.

**Tests:** `tests/test_rollout_buffer.py` and `tests/test_a2c.py` cover:
- GAE worked out by hand, and the losses of one update rebuilt from the formulas
- the mask, and the forced `END_TEST` never moving the actor
- no update in the middle of a test
- save / load giving an identical agent that keeps learning
- one run through the real campaign loop

A mutation check (18 bugs planted on purpose, one at a time, in a copy) was caught 18 of 18 times.
