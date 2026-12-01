# Trials: A2C without the "random" actions

Run 2026-11-27 (the team). **Trials only:** no repo code changed, and this file is not committed.
Compare with `docs/results/a2c_vs_ddqn_results.md` (A2C with all 9 actions).

- **Trial 1** (§1–§5): `BASELINE` forbidden.
- **Trial 2** (§6): `BASELINE` and `RAND50` forbidden. **Best result of the project so far:** a directed plan that closes 64/64 in **one Questa run, ~79 cycles** (ideal: 67).

## 0. How to read this doc (campaigns, tests, blocks)

The agent plays a **coverage game**:

| Word | Meaning | Analogy |
|---|---|---|
| **Campaign** | One attempt to reach 64/64 coverage, starting from 0 bins. It ends when all 64 bins are covered or after 30 tests (`campaign_budget`), whichever comes first. | one game |
| **Test** | One simulation (one Questa run). The agent writes a plan of up to 10 blocks plus `END_TEST`, the simulation runs it, and the new bins are added to the campaign's total. | one turn |
| **Block** | One piece of stimulus inside a plan, e.g. `WRITE` = write for 10 cycles, `IDLE` = do nothing for 4 cycles. 9 blocks exist (`fifo_rl/plan/actions.py`). | one move |

**How many campaigns the agents play:**

| Phase | Campaigns | What happens |
|---|---|---|
| Training | 3,000 per seed (A2C), 2,000 (DDQN) | The agent plays and learns from every campaign. |
| Validation (inside training) | 50, every 100 training campaigns | It plays without learning; the best validation becomes `best.pt`. |
| Final evaluation | 300 on the fake FIFO, 10 on real Questa | Unseen campaigns, no learning: the reported numbers. |

Every campaign has its own random seed, so simulations differ a little between campaigns. Validation always uses the same 50 campaigns (seed + 1000), and evaluation uses unseen ones (seed + 2000).

**Reading the numbers:**
- "**Closes 100% of campaigns**": every campaign reached 64/64 before using its 30 tests.
- "**Closes in 1.8 tests**" (expected tests): on average 1.8 simulations per campaign. A campaign that does not close counts as 30.
- "**Closes in 1 test**": a single simulation reached 64/64.
- "**First 100% at campaign 600**": after 600 training campaigns, the agent closed all 50 validation campaigns for the first time.
- **Greedy** = the agent always takes its most likely block (the normal way to evaluate). **Sampled** = it rolls its dice with its learned probabilities.
- **Seed** = one independent training run. We train 3 seeds to see whether the result is reliable or luck.

## 1. Question

With all 9 actions, A2C settled on `BASELINE` ×10 on 2 of 3 seeds. That is the constrained-random recipe (70% write, 30% read, 10% reset, from the verification plan's FIFO_4), so the agent just copied constrained random. Is `BASELINE` a shortcut that stops the agent from learning a real strategy?

**Test:** forbid `BASELINE` and train again under exactly the same conditions.

## 2. Set-up

- Same as the main A2C run: step-2 reward (`--reward-mode action`), γ 0.99, `cycle_cost` 0, all A2C defaults from `configs/default.yaml` (`ent_coef` 0.01, `a2c_lr` 7e-4, K = 4 tests per update, …).
- 3 seeds (0, 1, 2) × 3,000 campaigns on the fake FIFO. Validation on 50 campaigns every 100 campaigns, with the new checkpoint rule (fewest expected tests, then cycles).
- Evaluation: greedy, 300 unseen fake campaigns (seed + 2000), for `best.pt` and `last.pt`. The same campaigns as the main A2C run.
- **How `BASELINE` was removed:** with A2C's existing legality mask, `BASELINE` is marked illegal in every state, so its probability is exactly 0 in both acting and learning. The state (93 numbers) and the network outputs (9) stay the same. This is done by patching `legal_mask` at runtime in a separate script (§11), so the repo is unchanged. Not done for the DQN.
- Not run on Questa. The fake FIFO matches Questa bin for bin (`tests/test_questa_real.py`), and the main A2C run showed the same ranking on both.

## 3. Results (300 unseen campaigns, mean of 3 seeds)

| Agent | Closed | Expected tests | Cycles |
|---|---|---|---|
| Random block each step | 99.1% | 8.90 | 462 |
| Constrained random (`BASELINE` ×10) | 100% | 1.76 | 319 |
| A2C **with** `BASELINE`, `best.pt` | 100% | **1.70** | 294 |
| A2C **with** `BASELINE`, `last.pt` | 100% | 1.77 | 315 |
| **A2C without `BASELINE`, `best.pt`** | **100%** | 1.80 | **194** |
| A2C without `BASELINE`, `last.pt` | 99.9% | 2.09 | 225 |
| *Step-2 DDQN (200 campaigns, `docs/results/random_vs_step1_vs_step2.md`)* | 100% | 2.14 | 260 |
| *Best possible (the directed 9-block plan)* | 100% | 1 | 67 |

Per seed, without `BASELINE`:

| Seed | `best.pt`: tests / cycles | `last.pt`: tests / cycles (closed) |
|---|---|---|
| 0 | 1.93 / 207 | 2.17 / 237 (100%) |
| 1 | 1.73 / 186 | 2.27 / 242 (100%) |
| 2 | 1.75 / 189 | 1.83 / 197 (99.7%) |

## 4. What the agent learned

Without `BASELINE`, all three seeds (`best.pt`) play the same 4-block pattern in their first test, repeated to fill the plan:

```
seed 0:  RAND50 WRITE RAND50 RESET_TRAFFIC RAND50 WRITE RAND50 RESET_TRAFFIC RAND50 WRITE
seed 1:  WRITE RAND50 RESET_TRAFFIC RAND50 WRITE RAND50 RESET_TRAFFIC RAND50 WRITE RAND50
seed 2:  RAND50 WRITE RAND50 RESET_TRAFFIC RAND50 WRITE RAND50 RESET_TRAFFIC RAND50 WRITE
```

In words: random traffic → fill toward full (`WRITE`) → random traffic → reset in the middle of traffic (`RESET_TRAFFIC`, the only block that reaches the 3 reset-only bins).

- Three independent seeds converged on the same recipe, so it is a stable solution, not luck.
- It is built from basic blocks and is more structured than `BASELINE` ×10.
- Plans are still always the full 10 blocks (`END_TEST` forced). The agent never ends a test early, because with `cycle_cost` 0 a longer plan costs nothing.

**How it got there** (validation, closure / expected tests):
- **Campaigns 0–500 (all seeds) and up to 1,000 (seed 0):** the greedy policy was `RAND50` ×10. That is the next "random-like" block after `BASELINE`, and it was **stuck at 61/64**, because `RAND50` never resets, so the 3 reset-only bins are never hit.
- **First 100%:** campaign 1,200 (seed 0; 98% at 1,100), 800 (seed 1) and 600 (seed 2), once `RESET_TRAFFIC` entered the plan.

## 5. Stability

Validation closure fell back after first reaching 100%. The main A2C run (with `BASELINE`) never did this after campaign 500.

| Seed | Drops after first reaching 100% |
|---|---|
| 0 | 94% at 1,700; 98% at 2,300 (small) |
| 1 | 0% at 1,000–1,200; 0% at 1,600; 82% at 1,800 |
| 2 | 0% at 800; 0% at 1,200; 20% at 1,400; 84% at 2,300 |

- `last.pt` is worse than `best.pt` by 0.08–0.55 tests. Seed 1's final weights partly slid back to `RAND50` ×10 (it played it in 362 of its 682 eval tests). So, like DDQN, this variant **needs `best.pt`** when played greedily.

### 5.1 Why: greedy evaluation is unstable, not the agent

The drops happen **only in greedy validation**. In the same campaigns, the training games (sampled play, rolling the policy's dice) stayed steady.

| Seed 1, campaign | Greedy validation closure | Training (sampled): tests per campaign | Entropy | Greedy plan |
|---|---|---|---|---|
| 900 | 100% | 2.80 | 0.82 | test 1: `RAND50 RESET_TRAFFIC RAND50 WRITE …`, later tests `RAND50` ×10 |
| 1,000–1,200 | **0%** | 2.36 / 3.10 / 2.15 | 0.91 / 0.80 / 0.74 | `RAND50` ×10 |
| 1,300–1,400 | 100% | 2.26 / 2.10 | 0.67 / 0.72 | `RAND50 WRITE RAND50 RESET_TRAFFIC …` |
| 1,600 | **0%** | 2.37 | 0.47 | `RAND50` ×10 |
| 1,700 | 100% | 2.08 | 0.65 | `RAND50 WRITE RAND50 RESET_TRAFFIC …` |

Seed 2 looks the same: greedy `RAND50 WRITE` ×5 at 800 (0%), `RAND50` ×10 at 1,200 (0%), `WRITE` ×10 at 1,400 (20%), while sampled training stays at 2.0–3.8 tests per campaign.

**The mechanism:**
1. Closing 64/64 needs at least one `RESET_TRAFFIC` (the only block that hits the 3 reset-only bins).
2. At each plan position the policy gives `RESET_TRAFFIC` roughly 20–30% probability, a little less than `RAND50`. Entropy stays around 0.5–1.1, so the policy is still spread out.
3. **Sampled play:** over 10 blocks, at least one `RESET_TRAFFIC` almost always appears, so the campaign closes.
4. **Greedy play** takes the most likely block at every position, and that is never `RESET_TRAFFIC`. The plan becomes `RAND50` ×10 and stops at 61/64. Greedy play is deterministic, so the next test is the same plan again: 30 tests, 0% closure.
5. A tiny update that moves `RESET_TRAFFIC` from just above to just below `RAND50` at one position flips the greedy plan from "closes" to "never closes". The agent barely changed, but its greedy score jumps between 100% and 0%.
6. **A second effect (distribution shift):** during training the dice nearly always hit the reset bins in the first test, so the state "everything covered except the reset bins" is rarely seen. The agent never learns to respond to it, and greedy play walks right into it. At campaign 900 the greedy first test still contained `RESET_TRAFFIC`, so the reset bins were covered and `RAND50` ×10 in the later tests was harmless. At campaign 1,000 the first test flipped to `RAND50` ×10 as well, and every later test repeated it.

**Why `BASELINE` hid this:** `BASELINE` includes 10% reset, so even greedy `BASELINE` ×10 hits the reset bins and closes. With `BASELINE` available, the greedy plan is always safe, so training looked stable.

### 5.2 Test of the cheapest fix: sampled evaluation

Same checkpoints, same 300 unseen campaigns, played by sampling instead of greedily (with `BASELINE` still masked, see the note below):

| | Closed | Expected tests | Cycles | Per seed (tests / cycles) |
|---|---|---|---|---|
| `best.pt`, greedy | 100% | **1.80** | **194** | 1.93/207, 1.73/186, 1.75/189 |
| `last.pt`, greedy | 99.9% | 2.09 | 225 | 2.17/237, 2.27/242, 1.83/197 |
| `best.pt`, sampled | 100% | 2.18 | 227 | 2.09/220, 2.05/221, 2.41/240 |
| **`last.pt`, sampled** | **100%** | 1.87 | 202 | 2.12/224, 1.78/197, 1.71/184 |

**Note (corrected 2026-11-27):** a first version of this table was made with `run_campaign eval --sample`, which does not know a block was forbidden. Those runs played `BASELINE` in 1–10% of blocks, because its never-trained score still gives it a small probability. They were redone with the mask kept (`a2c_forbid_eval.py`, §11). The numbers changed by at most 0.3 tests and the conclusions did not change. The leaked runs are kept as `LEAKED_evalfake300_*`. **Rule: a forbidden block must stay masked at evaluation too.** Greedy evaluations were not affected (0 `BASELINE`).

- With sampled play, the **final weights never fail a campaign** and are almost as good as the best greedy checkpoint. So the end of training was fine; greedy testing made it look broken.
- `best.pt` gets worse when sampled. It was chosen *by greedy validation*, so it is the checkpoint that happened to be good greedily, not the best policy overall. Selection and evaluation should use the same way of playing.

### 5.3 Possible fixes (easiest first)

1. **Validate and evaluate with sampled play** for this variant. `train()` validates greedily today; letting validation sample (with fixed seeds, so it stays repeatable) is a small change. `best.pt` would then no longer depend on which block happens to be on top. Tested in §5.2: it works.
2. **Make the policy commit before greedy play.** Decay `ent_coef` from 0.01 to 0 over training, or train longer, so the policy becomes confident and `RESET_TRAFFIC` becomes the top choice where it is needed. Then greedy play works too. **Implemented and tested: §5.4.**
3. **Smoother updates.** A lower `a2c_lr` (3e-4) or more tests per update (`a2c_rollout_tests` 8) moves the probabilities less per update, so there are fewer flips. Already part of the planned sweep.
4. **Reward / curriculum** (bigger change, team decision). For example, a bonus for closing within the current test would make the agent place `RESET_TRAFFIC` on purpose instead of by chance.

### 5.4 Fix 2 tried: entropy decay (2026-11-30)

**What it is (in simple words).** The entropy bonus (`ent_coef`) rewards the agent for keeping its probabilities spread out. That is useful early (it keeps exploring), but with a constant bonus the agent never becomes certain: `RESET_TRAFFIC` stays the second choice at ~30% everywhere, so sampled play uses it and greedy play never does (§5.1). Entropy decay lowers the bonus during training, from `ent_coef` (0.01) to `ent_coef_end` (0) over the first `ent_decay_campaigns` campaigns. The agent explores first, then is free to commit, so its top choices become its real plan.

**Implementation** (branch `feat/a2c-curriculum`): config keys `ent_coef_end` and `ent_decay_campaigns` (0 = off), `A2CAgent.set_ent_coef()`, set by `train()` before every campaign. The value is logged per test (`ent_coef` column) and saved in the checkpoint. README, "Entropy decay".

**Set-up:** the project's new default block set (8 blocks, `BASELINE` forbidden, `RAND50` kept), step-2 reward, γ 0.99, 3,000 campaigns, 3 seeds. Two schedules: decay over 1,500 or 2,000 campaigns. Evaluated on 300 unseen fake campaigns, greedy and sampled, `best.pt` and `last.pt`.

**Results** (mean of 3 seeds; every evaluation closed 100% of campaigns except one sampled run at 99.3%):

| | `best.pt` greedy: tests / cycles | `last.pt` greedy | `best.pt` sampled | `last.pt` sampled |
|---|---|---|---|---|
| Constant bonus (Trial 1, §3 / §5.2) | 1.80 / 194 | 2.09 / 225 (99.9% closed) | 2.18 / 227 | 1.87 / 202 |
| **Decay over 1,500** | **1.65 / 179** | 2.33 / 249 | 1.98 / 214 | 2.41 / 257 |
| Decay over 2,000 | 1.74 / 192 | 2.13 / 231 | 2.11 / 233 | 2.22 / 239 |
| *Constrained random (`BASELINE` ×10)* | *1.76 / 319* | | | |

Per seed, `best.pt` greedy: decay 1,500: 1.66 / 180, 1.61 / 175, 1.68 / 182; decay 2,000: 1.73 / 193, 1.72 / 185, 1.78 / 198.

**Stability of greedy validation** (closure below 100% after the first 100%):

| Run | Before the bonus reached 0 | After |
|---|---|---|
| Constant bonus (Trial 1) | 0% several times | 0% still at campaign 1,600 (seed 1), 84% at 2,300 (seed 2) |
| Decay 1,500, seed 0 | 0% at 800–1,200 | 82–98% four times, never 0% |
| Decay 1,500, seed 1 | 0% until 1,500 (first 100% only then) | none |
| Decay 1,500, seed 2 | 0% six times | none after 1,600 |
| Decay 2,000, seed 0 | 0% at 1,200 | none after 1,700 (98%) |
| Decay 2,000, seed 1 | 0% at 1,100 | none after 1,900 (96%) |
| Decay 2,000, seed 2 | 0% at 500–1,000 | none |

**Plans learned** (greedy, first test, identical in all 300 campaigns): all 6 runs found the same recipe as Trial 1, now with `RESET_TRAFFIC` placed on purpose, e.g. `RAND50 WRITE RAND50 RESET_TRAFFIC` repeated (decay 2,000 seed 1). About 60–65% of the blocks are `RAND50` in `best.pt`, ~79% in `last.pt`.

**What it shows:**
1. **The greedy collapse is fixed once the bonus is low.** After the decay ended, no run dropped to 0% again; the worst check was 82%. With a constant bonus, drops to 0% kept happening until the end. The policy commits, so the greedy plan is the plan the agent really plays: at the end, greedy and sampled give almost the same numbers (e.g. decay 1,500 `last.pt`: 2.33 vs 2.41 tests).
2. **Best 8-block A2C so far.** Decay 1,500 `best.pt`: **1.65 tests, 179 cycles**. Constrained random needs 1.76 tests and 319 cycles, so A2C now beats it on both, by ~6% on tests and ~44% on cycles. All 3 seeds are within 0.07 tests of each other.
3. **Not fixed: `last.pt` is worse than `best.pt`** (2.1–2.3 vs 1.65–1.74 tests), though it still closes 100%. The first test is the same plan; the difference is in the follow-up tests, where the final policy uses more `RAND50` (~79% of blocks) and needs more of them. Once the bonus is 0, the agent stops exploring and keeps whatever follow-up plan it has, even when a slightly better one existed earlier. So `best.pt` is still needed, but the risk is now "a slightly worse plan", not "0% closure".
4. **1,500 vs 2,000:** 1,500 gives the better `best.pt` (1.65 vs 1.74), 2,000 the better `last.pt` (2.13 vs 2.33). With 3 seeds the difference is small; either works. Decay 1,500 seed 1 found its first 100% only at campaign 1,500, exactly when the bonus reached 0, so a shorter decay may be risky.

**Adopted as the default (2026-11-30):** `ent_decay_campaigns: 1500`, `ent_coef_end: 0.0` in `configs/default.yaml` (give `--ent-decay-campaigns 0` for the old constant bonus).

**Possible next steps:** keep a small final bonus (`ent_coef_end` ≈ 0.001–0.002) instead of 0, so the agent can still improve its follow-up tests after committing; or a decay over 2,000 with a longer run. Then use the chosen setting as the default for the A2C vs DDQN comparison on the 8 blocks.

**Data** (git-ignored): `fifo_rl/runs/campaign/a2c_entdecay/decay{1500,2000}_seed{0,1,2}/` and `evalfake300_decay*_{best,last}_{greedy,sampled}_seed*/`. Reproduce one run:

```bash
python -m scripts.run_campaign train --agent a2c --reward-mode action --gamma 0.99 --ent-decay-campaigns 1500 \
       --seed 0 --out runs/campaign/a2c_entdecay/decay1500_seed0
```

### 5.5 A2C vs DDQN on the 8 blocks, with both agents tuned (2026-11-30 / 12-01)

**Why:** a fair comparison needs both agents tuned with a similar, stated effort, and the setting chosen on **validation**, not on the final evaluation campaigns. A2C got 3 settings (constant bonus, entropy decay over 1,500 or 2,000; §5.4). DDQN got 5, because it has more knobs and its instability is its known weakness.

**Common set-up:** 8 blocks (`BASELINE` forbidden, the default), step-2 reward, γ 0.99, double DQN, 3,000 campaigns, seeds 0–2, single-threaded runs, validation on 50 campaigns every 100, the same `best.pt` rule.

**DDQN settings tried** (validation; "drops" = checks below 100% closure after the first 100%):

| Setting | Changes | Drops | Best validation (tests) | End of training |
|---|---|---|---|---|
| A | `train_freq` 1, lr 5e-4, ε decay 80k | 10–21 | 2.44–4.38 | **0% on all 3 seeds** (stopped at ~2,000–2,700) |
| B | `train_freq` 4, lr 5e-4, ε decay 80k | 13–23 | 1.9–2.2 | 38–72% closed |
| **C** | `train_freq` 4, **lr 1e-4, `target_sync` 1000, buffer 100k**, ε decay 80k | **3–8** | 2.06 / 2.16 / 2.12 | **92–100% closed** |
| D | `train_freq` 4, lr 5e-4, ε decay **40k** | 11–21 | **1.84 / 1.96 / 1.92** | 72–100%, but 12–26% in its last checks |
| E | `train_freq` 4, lr 5e-4, ε decay **160k** | 14–20 | 1.8 / 2.3 / 2.26 | 34–82% |

**Chosen: C**, the only setting that fixes DDQN's collapses. **Adopted as the DQN default in `configs/default.yaml` (2026-12-01).** D finds slightly better best checkpoints but keeps collapsing; a stable agent is more useful than one that only looks good through its single best checkpoint.

**Final evaluation** (300 unseen fake campaigns, greedy, mean of 3 seeds):

| | `best.pt`: closed / tests / cycles | `last.pt`: closed / tests / cycles |
|---|---|---|
| **A2C, entropy decay 1,500** | **100% / 1.65 / 179** | **100% / 2.33 / 249** |
| DDQN, tuned (C) | 99.3% / 2.28 / 215 | 98.8% / 2.84 / 229 |
| DDQN, untuned (B) | 100% / 2.23 / 210 | 56% / 15.0 / 1,013 |
| Constrained random (`BASELINE` ×10) | 100% / 1.76 / 319 | |

Per seed, DDQN C `best.pt`: 2.11 / 209, 2.13 / 194, 2.59 / 244 (98% closed); `last.pt`: 2.72, 2.81, 2.98 tests.

**Plans DDQN C learned** (greedy, first test, all 300 campaigns): mixes of `RAND50`, `WRITE`, `READ` and `RESET_TRAFFIC`, e.g. seed 0 `RAND50 WRITE READ RESET_TRAFFIC RAND50 WRITE WRITE_READ WRITE RESET_TRAFFIC RAND50`. Seeds 1 and 2 **end their first test themselves** after 8–9 blocks (`END_TEST` chosen, not forced), something A2C never did. DDQN's follow-up tests are less consistent (the same plan in only 37–271 of the campaigns that need one).

**What it shows:**
1. **Tuning fixed DDQN's collapse.** Its final weights went from 56% to 98.8% closure. The key was smaller, slower updates (lower learning rate, a target network refreshed less often, a bigger replay memory), not exploration length (D, E) and not more learning steps (A).
2. **Learning after every block (`train_freq` 1) is worse, not just slower**: all three seeds ended at 0%. DDQN overwrites what it learned too quickly.
3. **Tuning did not make DDQN's plans better:** its best checkpoint is about the same as untuned (2.28 vs 2.23 tests), and a few campaigns still fail (98–99%).
4. **A2C is better on every measure:** fewer tests (1.65 vs 2.28), fewer cycles (179 vs 215), 100% closure for both checkpoints, smaller spread between seeds.
5. **Against constrained random** (1.76 tests, 319 cycles): A2C beats it on both tests and cycles. Tuned DDQN uses ~33% fewer cycles but more tests, and each test is a separate Questa start-up.

**Data** (git-ignored): `fifo_rl/runs/campaign/ddqn_tune/{A_tf1,C_steady,D_eps40k,E_eps160k}_seed{0,1,2}/`, `evalfake300_C_{best,last}_seed*/`; setting B: `fifo_rl/runs/campaign/ddqn_8blocks_tf4/`. Reproduce setting C:

```bash
python -m scripts.run_campaign train --agent dqn --double true --reward-mode action --gamma 0.99 --n-campaigns 3000 \
       --train-freq 4 --lr 1e-4 --target-sync 1000 --buffer-capacity 100000 --eps-decay-steps 80000 \
       --seed 0 --out runs/campaign/ddqn_tune/C_steady_seed0
```

### 5.6 Same-day Questa check (2026-12-01)

**Set-up:** real Questa, 10 campaigns, `--seed 0` (the same 10 campaigns as every earlier Questa table), all runs one after another on the same evening (00:14–00:21). `best.pt` of the two tuned agents (§5.5), greedy, 3 seeds each, plus constrained random and `FIFO_test` (one long constrained-random run).

| | Closed | Questa runs per campaign | Cycles | Wall time per campaign |
|---|---|---|---|---|
| **A2C, entropy decay 1,500** (seeds 0 / 1 / 2) | **30/30** | **1.80** (1.9 / 1.9 / 1.6) | **194** (204 / 204 / 174) | 4.1 s (4.7 / 3.3 / 4.4) |
| DDQN, tuned C (seeds 0 / 1 / 2) | 30/30 | 2.23 (2.0 / 2.2 / 2.5) | 215 (200 / 201 / 244) | 4.7 s (3.5 / 4.9 / 5.7) |
| Constrained random (`BASELINE` ×10) | 10/10 | 2.0 | 362 | 3.5 s |
| `FIFO_test` | 10/10 | 1 | 379 needed (275–538), 10,200 simulated | 2.6 s |

Every Questa test passed (no UVM errors), and neither agent ever played `BASELINE`.

**What it shows:**
1. **Questa confirms the fake FIFO.** A2C: 1.80 runs / 194 cycles on Questa vs 1.65 / 179 on 300 fake campaigns; DDQN: 2.23 / 215 vs 2.28 / 215. The small differences are expected from only 10 campaigns.
2. **A2C needs the fewest runs of the three agents** (1.80 vs 2.0 for constrained random and 2.23 for DDQN), and both agents need ~40–46% fewer cycles than constrained random.
3. **Wall time does not follow the number of runs here.** Single Questa runs took 1.6–7.4 s on this PC (start-up time varies a lot), so per-campaign wall times of 3.3–5.7 s are mostly noise. Example: A2C seeds 0 and 1 needed exactly the same runs and cycles (1.9 runs, 204 cycles) and took 4.7 s vs 3.3 s. Compare runs and cycles, not seconds; claiming a wall-time win would need repeated, interleaved timing.
4. **`FIFO_test` is still the fastest in seconds** (one run, 2.6 s), as expected: one long simulation pays the Questa start-up only once. The agents simulate ~50× fewer cycles (194 vs 10,200), which would matter more on a slower simulation or with a live Questa session kept open between tests.

**Data** (git-ignored): `fifo_rl/runs/campaign/final8_questa/{baseline,a2c_seed0-2,ddqn_seed0-2}/`, `fifo_rl/runs/questa/tests/fifo_test_final8/summary.json`; per-test Questa files under `fifo_rl/runs/questa/tests/`.

### 5.7 All 9 blocks again, with entropy decay (2026-12-01)

**Question:** the 9-block A2C result (copies `BASELINE`) is from before entropy decay. Does the current agent still copy constrained random when `BASELINE` is allowed?

**Set-up:** `--forbidden-blocks []` (all 9 blocks), entropy decay over 1,500 (the default), step-2 reward, γ 0.99, 3,000 campaigns, 3 seeds; 300 unseen fake campaigns.

| Seed | `best.pt` and `last.pt`: tests / cycles | Constrained random on the same campaigns |
|---|---|---|
| 0 | 1.72 / 311 | 1.72 / 311 |
| 1 | 1.73 / 314 | 1.73 / 314 |
| 2 | 1.83 / 332 | 1.83 / 332 |

All 3 seeds play `BASELINE` ×10 in every test (100% of their blocks), so the numbers equal constrained random to the decimal. Training was perfectly stable (one validation dip to 94%) and `last.pt` = `best.pt`.

**What it shows:** entropy decay helps the agent **commit**, not **discover**. Here it commits even faster, to the first good-enough plan it finds, which is `BASELINE`. The three ways to treat `BASELINE`, all with the current agent and the same 300 campaigns:

| `BASELINE` is… | Tests | Cycles | Plan |
|---|---|---|---|
| allowed from the start (this section) | 1.76 | 319 | constrained random (`BASELINE` ×10) |
| **forbidden** (the default, §5.4) | **1.65** | **179** | its own random + directed mix |
| hidden first, allowed later (the team's curriculum, `docs/a2c_curriculum_masking.md`) | 1.01 | 78 | near-ideal directed plan, 0% random blocks |

**Data** (git-ignored): `fifo_rl/runs/campaign/a2c_9blocks_decay/`.

### 5.8 Exploration bonus instead of hiding blocks: novelty bonus (2026-12-01, negative result)

**Question:** can the agent find the better plan **with `BASELINE` available and nobody hiding blocks**, if it is rewarded for trying new block sequences?

**What it is** (branch `feat/a2c-novelty`, off by default):
- Each chosen block adds `novelty_beta / sqrt(N)` to the reward the agent learns from.
- N counts how often the same situation and choice happened before: the same position in the plan, the same last 2 blocks, the same block. The key is read from the state itself.
- `BASELINE` after `BASELINE` is chosen thousands of times, so its bonus becomes tiny. Rare orders earn more, so the agent tries them.
- The counts never reset, so every bonus only shrinks. On top of that, `novelty_beta` falls linearly to 0 over the first 1,500 campaigns (`novelty_decay_campaigns`). In the end only coverage counts.
- A forced `END_TEST` earns no bonus. The logged coverage reward is unchanged.
- Config: `novelty_beta`, `novelty_decay_campaigns`, `novelty_history`; tests.csv column `novelty_bonus`.

**Set-up:** all 9 blocks (`BASELINE` allowed), no curriculum, entropy decay on, `novelty_beta` ∈ {0.02, 0.05, 0.1} (one new bin = 1/64 ≈ 0.016, so 0.05 ≈ 3 bins for a never-tried choice), 3 seeds each, 3,000 campaigns; 300 unseen fake campaigns.

**During the bonus** it did change behaviour: in campaigns ~300–700, `BASELINE` was only 4–24% of the blocks, against 39–71% without the bonus at the same stage.

**Results** (tests / cycles / share of `BASELINE` blocks):

| `novelty_beta` | `best.pt` seeds 0 / 1 / 2 | `last.pt` |
|---|---|---|
| 0.02 | 1.68 / 287 / 88%, 1.71 / 294 / 88%, 1.85 / 327 / 95% | 100% `BASELINE` (all 3) |
| 0.05 | 1.72 / 311 / 100%, 1.90 / 311 / 79%, 1.73 / 298 / 88% | 80–100% `BASELINE` |
| 0.1 | 1.72 / 311 / 100%, 1.73 / 314 / 100%, 1.68 / 289 / 88% | 80–100% `BASELINE` |
| *No bonus (§5.7)* | *1.76 / 319 / 100%* | |
| *Curriculum* | *1.01 / 78 / 0%* | |

Every learned plan is `BASELINE` ×10, or `BASELINE` with an occasional `WRITE` or `RAND50`: constrained random again, at best a few percent fewer cycles. While the bonus was active, greedy validation also dropped repeatedly (up to campaign 1,500).

**The key finding:** in all 9 runs, **exploration never found a good directed plan, not even once.** Of the 7,000+ training campaigns that closed coverage in one test, **zero** used only directed blocks. So the agent did not forget a good plan; it never found one. That also means **self-imitation learning would not help here**: it can only reinforce a good plan that exploration found at least once.

**Why it fails:**
1. **A needle in a haystack.** The directed plan needs ~10 blocks in a specific order. The bonus makes each step a little more adventurous, but hitting that exact sequence by chance is very unlikely.
2. **The reward favours `BASELINE` at every single step.** Step 2 credits each block with the new bins it covers. Early in a test, one `BASELINE` block (write + read + reset at once) covers more bins than any single directed block. So step by step `BASELINE` looks better, and the directed plan only wins as a whole sequence. A step-by-step learner keeps choosing `BASELINE`.

**Why the curriculum works instead:** with `BASELINE` and `RAND50` hidden, directed blocks are the only option, so the per-block reward leads the agent step by step to the directed plan. Once learned, it earns more in total, so the agent keeps it when the random blocks come back.

**Lessons for the report:**
- Here, the problem is not only exploration: the per-block reward itself points to `BASELINE` at every step. An exploration bonus alone cannot fix that.
- Curriculum learning (simple building blocks first, shortcuts later) is the approach that worked, and it is a standard RL idea, not only "hiding the answer".
- **Future work:** a reward that credits a whole test's plan rather than each block (attacks reason 2 directly; changes the shared reward); curiosity methods for bigger state spaces (RND); self-imitation once exploration can find the good plan at least once.

**Data** (git-ignored): `fifo_rl/runs/campaign/a2c_novelty/beta{0.02,0.05,0.1}_seed{0,1,2}/` and `evalfake300_beta*_{best,last}_seed*/`. Reproduce one run:

```bash
python -m scripts.run_campaign train --agent a2c --reward-mode action --gamma 0.99 --forbidden-blocks "[]" \
       --novelty-beta 0.05 --seed 0 --out runs/campaign/a2c_novelty/beta0.05_seed0
```

## 6. Trial 2: without `BASELINE` and `RAND50`

**Idea:** in Trial 1 the agent first fell back on `RAND50` ×10, the next "random traffic" block. With `RAND50` also removed, no random block remains that can be repeated. `RESET_TRAFFIC` is random, but reset is held all the time, so the FIFO stays empty. Every other block is directed. The ideal 1-test plan (`WRITE IDLE READ WRITE_READ IDLE WRITE WRITE_READ IDLE RESET_TRAFFIC`) only uses blocks that are still allowed.

**Set-up:** the same as Trial 1 (§2), with both blocks masked during training **and during evaluation** (§5.2 note). Evaluated greedily and sampled, `best.pt` and `last.pt`, on 300 fake campaigns, then `best.pt` on real Questa (10 campaigns, `--seed 0`, the same campaigns as `docs/results/a2c_vs_ddqn_results.md`).

### 6.1 Results, fake FIFO (300 unseen campaigns)

| Seed | `best.pt` greedy: closed / tests / cycles | `last.pt` greedy | `best.pt` sampled | `last.pt` sampled |
|---|---|---|---|---|
| 0 | 100% / 1.01 / **72** | 100% / 1.01 / 78 | 100% / 1.31 / 94 | 100% / 1.08 / 84 |
| 1 | 99.7% / 1.10 / 90 | 99.7% / 1.10 / 90 | 100% / 2.49 / 204 | 98.3% / 1.64 / 130 |
| 2 | 100% / **1.00** / 83 | 100% / 1.00 / 83 | 100% / 1.91 / 145 | 100% / 1.10 / 91 |
| **Mean** | **99.9% / 1.04 / 82** | 99.9% / 1.04 / 84 | 100% / 1.90 / 148 | 99.4% / 1.27 / 102 |

- Seed 1's 1.10: in 299 of 300 campaigns it closed in one test. In campaign 241 its first test reached 62/64 instead of 64, and in that state the greedy plan has no `RESET_TRAFFIC`, so it repeated a plan without reset 29 times (charged the full 30 tests). It is the same weakness as §5.1, point 6: a state that training rarely visits.
- Seed 0 needed a second test in 3 of its 300 campaigns.
- Here **greedy beats sampled**, the opposite of Trial 1. The policies became confident (they committed to one plan), so sampling only adds mistakes.

### 6.2 Results, real Questa (10 campaigns, same campaigns as all earlier Questa numbers)

| | Reached 64/64 | Questa runs per campaign | Cycles | Wall time per campaign |
|---|---|---|---|---|
| Constrained random (`BASELINE` ×10) | 10/10 | 2.0 | 362 | 4.9 s |
| A2C, all 9 actions | 30/30 | 1.83 | 318 | 4.4 s |
| Step-2 DDQN (2026-11-18) | 30/30 | 2.17 | 273 | 5.6 s |
| **A2C, no `BASELINE` / `RAND50`** (seeds 0 / 1 / 2) | **30/30** | **1.0** | **79** (71 / 83 / 83) | **2.3 s** (2.6 / 1.8 / 2.6) |
| `FIFO_test` (one long CRV run) | 10/10 | 1 | 379 needed, 10,200 simulated | 3.1 s |

- All 30 Questa tests passed (no UVM errors) and each reached 64/64 in its single run. The fake FIFO predicted exactly this (71 / 83 / 83 cycles).
- **This is the first agent that needs fewer cycles than `FIFO_test` needs to reach 64/64 (79 vs 379, about 5×) and uses one run like it.** It simulates 79 cycles instead of 10,200.
- **Wall time:** 2.3 s vs 3.1 s for `FIFO_test`, both measured on 2026-11-27. But single runs varied from 1.7 s to 4.3 s on this PC (Questa start-up dominates), so this gap is within the noise. Claim "as fast as `FIFO_test`, with 130× fewer simulated cycles", not "faster", unless a repeated, interleaved timing confirms it.

### 6.3 The plans it learned

`best.pt`, greedy, identical in all 300 fake campaigns and all 10 Questa campaigns:

```text
seed 0:     RESET_TRAFFIC WRITE IDLE WRITE_READ IDLE WRITE READ WRITE_READ IDLE WRITE_READ      (71 cycles)
seeds 1, 2: RESET_TRAFFIC WRITE READ WRITE_READ IDLE RESET_TRAFFIC WRITE IDLE WRITE_READ IDLE   (83 cycles)
ideal:      WRITE IDLE READ WRITE_READ IDLE WRITE WRITE_READ IDLE RESET_TRAFFIC                 (67 cycles)
```

- Seeds 1 and 2 found **exactly the same plan** independently.
- Both plans are what a verification engineer would write: reset during traffic (reset-only bins), then fill, hold, read, boundary write/read at empty and full, and wait.
- Seed 0's plan uses the same blocks as the ideal plan in a different order, plus one block the ideal plan does not need. The extra cycles come from that, not from random traffic.
- Plans are still 10 blocks long; the agent never ends a plan early (`cycle_cost` 0, §7 point 5).

### 6.4 How training went

| Seed | First 1-test validation | `best.pt` from | Greedy drops after first 100% |
|---|---|---|---|
| 0 | 2,500 | 2,600 | 2 (1,300, 1,900) |
| 1 | 1,600 | 1,600 | 1 (700) |
| 2 | 2,300 | 2,300 | 4 (1,300, 1,500, 2,000, 2,600) |

- **Slow start:** for the first 600–1,200 campaigns, greedy validation was 0% on every seed, stuck at 45–61 bins with plans like `WRITE READ` ×5 or `WRITE WRITE_READ IDLE` ×3. Sampled training still closed 100% of its campaigns, in 5–9 tests each.
- **Then it found the plan and kept it:** by campaign 3,000, all seeds played their 1-test plan in every validation, and `last.pt` equals `best.pt` (within 0.01 tests). Unlike Trial 1, the end of training is stable, because the policy became confident in a plan that does not depend on luck.
- Training wall time: ~2 hours per seed (3 seeds in parallel on one CPU), much longer than Trial 1 (~10–15 min), because stuck greedy validations play all 30 tests in every validation campaign.

### 6.5 Why removing `RAND50` helped so much

- With a random block available, the cheapest thing to learn is "repeat the random block, then patch the missing bins". That closes in ~1.8 tests, so the push towards a precise plan is weak.
- With only directed blocks, each block gives the **same bins every time**. A plan either closes or it does not, and the step-2 reward credits each block exactly for the bins it adds. That is a clean, repeatable signal, and A2C can climb it to a full directed plan.
- It also makes greedy play safe at the end: a directed plan that closes once closes every time (§6.2: 30/30 on Questa).

## 7. What we learned (for the report)

1. **`BASELINE` acts as a crutch.** With it, A2C is very stable but lazy: it rediscovers constrained random and stops. Without it, A2C builds its own stimulus recipe from basic blocks.
2. **That recipe is cheaper.** It needs ~34% fewer cycles than A2C with `BASELINE` (194 vs 294) and fewer than step-2 DDQN (260), with almost the same number of tests (1.80 vs 1.70; constrained random 1.76).
3. **Trade-off: stability vs strategy.** Removing the easy option gives better plans and unsteady training (collapses mid-training, `last.pt` < `best.pt`). That matches what we saw with DDQN, which also learned more structured plans and was also unstable.
4. **Agents first look for "one block repeated".** With `BASELINE` it was `BASELINE` ×10, without it `RAND50` ×10. Only when that fails to close (61/64) do they add the missing block. Reward that a single repeated block can collect is the main thing that slows learning down.
5. **The reward still does not ask for short plans.** Every plan is 10 blocks. The ideal plan (1 test, 67 cycles) needs a reason to stop early: a non-zero `cycle_cost` or a per-block penalty. That is a team decision about the shared reward.
6. **Removing both random blocks gives the best agent of the project (Trial 2).** All 3 seeds learned a directed plan that closes 64/64 in **one Questa run and ~79 cycles** (30/30 campaigns on Questa), against 1.8–2.2 runs and 270–320 cycles for every earlier agent and 67 cycles for the hand-made ideal plan. Two seeds found the identical plan.
7. **The action set matters as much as the algorithm.** The same A2C, settings and reward went from "copies constrained random" (all 9 actions) to "cheaper random mix" (no `BASELINE`) to "near-ideal directed test" (no `BASELINE`, no `RAND50`). Random blocks are a shortcut that gives a weak learning signal; directed blocks give a clean one.
8. **Cost of the harder action set: slower learning.** 1,600–2,500 campaigns to the first 1-test plan (vs ~500 to a stable `BASELINE` plan), with 0% greedy closure for the first 600–1,200 campaigns. Training took ~2 hours per seed on CPU.
9. **Keep the mask at evaluation.** A forbidden block's score is never trained, so without the mask at evaluation the agent can still sample it (it did, in 1–10% of blocks, §5.2 note).
10. **With `BASELINE` available, the agent copies constrained random, whatever we tune** (§5.7, §5.8). Entropy decay makes it commit faster to that copy. A novelty bonus makes it explore other sequences for a while, but it never finds the directed plan and goes back to `BASELINE`. The per-block reward favours `BASELINE` at every step, so the problem is not only exploration.
11. **Curriculum learning is what works** (`docs/a2c_curriculum_masking.md`): directed blocks first, random blocks later. The agent then keeps the near-ideal directed plan (1 Questa run, 77 cycles) even when `BASELINE` is allowed again.

## 8. Is this really a better result? (honest assessment)

**On the numbers, yes.** Trial 2 beats every earlier agent on every metric: 1 Questa run instead of ~2, 79 cycles instead of 270–320, 30/30 campaigns closed. And the agent found the plan by itself: nobody gave it the order of the blocks, and two seeds found the identical plan independently. That is the strongest evidence in the project that RL can do coverage-directed stimulus generation.

**But it is not a clean win yet, because we changed the problem to get there:**

1. **We used knowledge of the answer.** `BASELINE` and `RAND50` were removed because we already knew the ideal plan does not need them. For a new design, nobody knows in advance which blocks are shortcuts. Choosing the action set by hand is part of the solution, and it is our part, not the agent's.
2. **The comparison with DDQN and the 9-action A2C is not fair yet.** They had all 9 actions. To say "A2C is better", DDQN must get the same 7 actions. The gain may come from the action set rather than from A2C (§9, experiment A).
3. **The agent learned one fixed test, not a strategy.** It plays the same plan in every campaign. An engineer could write that test by hand, and someone already did (the 67-cycle plan). So on this FIFO the agent rediscovered something known. It has not shown that it can react to what is still uncovered: its one failed campaign (§6.1, seed 1, campaign 241) is exactly a case where it had to adapt and could not.
4. **The FIFO covergroup is easy.** RL should help most where coverage is hard to hit and nobody knows the best test. This FIFO does not test that.
5. **Wall time is a tie, not a win.** Questa start-up dominates, so 79 vs 10,200 simulated cycles barely shows in seconds (§6.2).

**Suggested wording for the report:**

> With an action set made only of directed blocks, A2C discovers on its own a directed test that closes coverage in one simulation and ~79 cycles, close to the hand-written optimum (67). With random blocks available, both A2C and DDQN settle for constrained-random-like plans. So the action set strongly shapes what the agent learns.

That is an honest result and a real lesson. It is not proof that RL beats constrained random in general.

## 9. Next experiments (agreed: we do all three)

| | Experiment | Question it answers | Status |
|---|---|---|---|
| A | **DDQN with the same 7 actions** (no `BASELINE`, no `RAND50`), step-2 DDQN settings (2,000 campaigns, γ 0.99, lr 5e-4, ε decay 80,000, seeds 0–2) | Does the gain come from the action set or from A2C? | first try stopped at campaign ~545 (0% greedy, CPU overloaded by 12 runs); restarted single-threaded 2026-11-28 |
| B | **All 9 actions, but the random blocks cost something** (a per-block cost for `BASELINE` / `RAND50`, or a non-zero `cycle_cost`) | Does the agent avoid the shortcuts *by itself*? Then nobody has to choose the action set by hand, which is the more convincing version. | done for A2C (2026-11-28), results in §9.5 |
| B2 | **`cycle_cost` instead of a random-block cost** (e.g. 0.005, 0.01; no code change) | Does a cost on real simulation time give the same effect, without penalizing randomness itself? (§9.4) | to do |
| C | **A harder coverage model**, where the best test is not obvious (e.g. cross coverage, sequences, rare corner cases) | Does RL beat constrained random where it is supposed to? | longer term |

Notes for B: `cycle_cost` changes the shared reward, so both agents must be retrained, and it is a team decision. A cost only on the random blocks is closer to Trial 2 (it makes them unattractive instead of forbidden). Start with a small value, so closing coverage still pays more than the cost.

### 9.1 Which blocks are "random", and what a cost on them means

The **random blocks** choose write / read at random in each cycle, instead of a fixed pattern:

| Block | Per cycle | Cycles | Role |
|---|---|---|---|
| `BASELINE` | 70% write, 30% read, 10% reset | 18 | the verification plan's constrained-random recipe (FIFO_4) |
| `RAND50` | 50% write, 50% read | 10 | random traffic around the current fill level |
| `RESET_TRAFFIC` | 50% write, 50% read, reset held | 16 | random, but reset is held, so the FIFO stays empty; the only block that hits the 3 reset-only bins. **Not** counted as a shortcut: it stays free. |

**Cost:** today a block's reward (step 2) is the number of new bins it covers (scaled by 1/64). A cost would subtract a fixed amount each time the agent picks `BASELINE` or `RAND50`. Example with a cost of 0.5 bins: a `BASELINE` block that covers 5 new bins scores 5 − 0.5 = 4.5 instead of 5. Random blocks stay allowed but become less attractive. If the agent then prefers directed blocks **by itself**, that is more convincing than us forbidding them.

The other option, **`cycle_cost`**, already exists: it charges every simulated cycle of every block, so long plans cost more (`BASELINE` ×10 = 180 cycles; the directed plan ~70–80). It pushes towards short plans in general, not only away from random blocks, and it can be tried with no code change (`--cycle-cost 0.01`).

### 9.2 Why have random blocks at all?

On this FIFO, directed blocks alone are enough (Trial 2 proves it). The random blocks are there for reasons beyond this FIFO:

1. **It is in the project's title.** "AI-Based **Constrained Stimulus Generation**": constrained random is the industry-standard method, and a common RL set-up is an agent that tunes or mixes constrained-random settings. `BASELINE` and `RAND50` are those settings. Without them the project becomes "AI picks directed tests", a different (also valid) story.
2. **This FIFO is a special case.** All 64 bins are control states (full, empty, overflow, underflow, reset, …), and directed blocks control those exactly. Real covergroups often also have bins on data values, timing between events, or interleaved operations, which a few fixed directed blocks cannot reach. Random traffic explores combinations nobody thought to write.
3. **In a real project nobody knows the ideal sequence.** We know the 67-cycle plan only because it was worked out by hand for this small FIFO. For a bigger design nobody knows whether a directed-only plan exists, so random blocks are a safety net that always makes progress.
4. **Random blocks make early learning easy.** With them, A2C closed coverage within ~500 campaigns. With directed blocks only, it was stuck at 0% for the first 600–1,200 campaigns, because a directed plan works only in the right order.

So: removing the random blocks gives the best result on this FIFO (a valid finding), and keeping them keeps the set-up general. Experiment B asks whether the agent can learn **when** random traffic is worth it, without us deciding for it.

### 9.3 How to implement experiment B (cost on random blocks)

Where the reward is made today: `fifo_rl/campaign/reward_attributor.py`. Every block already gets `-cycle_cost * n_cycles * scale` (`_cycle_costs`), then the new bins it covers (step 2) or the test's new bins on `END_TEST` (step 1). `RewardConfig` (`fifo_rl/reward.py`) holds `step_cost` = 1 bin per test, `closure_bonus` = 10 and `scale` = 1/64.

Steps:

1. **Config** (`configs/default.yaml`): two new keys, defaults that change nothing:
   ```yaml
   random_block_cost: 0.0               # bins charged each time a block below is chosen (0 = off)
   random_blocks: [BASELINE, RAND50]    # the blocks that pay it
   ```
2. **`RunConfig`** (`fifo_rl/campaign/campaign_runner.py`): add a field `block_costs` (a dict block id → cost), built in `RunConfig.from_cfg` from the two keys with `ACTION_INDEX`.
3. **`RewardAttributor`** (`reward_attributor.py`): take `block_costs` in `__init__` (next to `cycle_cost`, with the same "must be ≥ 0" check), and in `_cycle_costs` subtract `block_costs.get(pa.spec.id, 0) * scale` per block. Both the step-1 and the step-2 attributor use `_cycle_costs`, so both get it.
4. **`CampaignRunner`** (line ~114): pass `config.block_costs` when building the attributor.
5. **Nothing else changes:** agents, launchers, state and Questa stay the same. The cost only changes the rewards the agent learns from; `new_bins`, closure and cycles are measured as before, so results stay comparable.
6. **Tests** (`tests/test_campaign.py` / `test_step2.py`):
   - with cost 0, rewards are exactly the same as today (no regression);
   - a plan with `BASELINE` gets `-cost * scale` on that block and nothing on the others;
   - a negative cost is refused.
7. **Logging:** add a column with the number of random blocks per test to `tests.csv`, so the share of random blocks over training can be plotted.
8. **Choosing the value:** the cost is in bins, like `step_cost` (1 bin per test).
   - Too small: nothing changes (`BASELINE` ×10 still wins).
   - Too big: the agent never uses random blocks even where they help.
   - `BASELINE` ×10 then costs 10 × cost bins per test. A first sweep: cost ∈ {0.25, 0.5, 1.0}.
9. **Experiment:** A2C (and later DDQN), all 9 actions, step-2 reward, γ 0.99, 3 seeds × 3,000 campaigns per cost value, plus `cycle_cost` ∈ {0.005, 0.01} as the no-code alternative. Report tests, cycles, closure, the share of random blocks in the learned plans, and Questa for the best setting.

**Success looks like:** with all 9 actions available, the agent's plans use few or no `BASELINE` / `RAND50` blocks and reach Trial 2's level (~1 test, ~80 cycles), with nobody choosing the action set.

### 9.4 Could a cost on random blocks hurt on another DUT?

**Question:** on this FIFO random blocks are not needed. On a DUT where they *are* needed, would a cost stop the agent from choosing a best plan that contains a random block?

**How the cost works: a price, not a ban.** For every block the agent effectively weighs "what it brings" against "what it costs":
- With a cost of 1 bin, a random block that hits 5 bins nothing else can reach still earns 5 − 1 = 4, so the agent keeps using it.
- It only drops random blocks when they bring about as much as a directed block would, which is the case on this FIFO, where directed blocks can hit every bin.
- Seen in our runs: with cost 0.25 the agent still uses `BASELINE` heavily, because it is still worth it. `RESET_TRAFFIC` is random too, has no cost and is the only way to the reset bins, and the agent always uses it.
- On a DUT where random traffic is truly needed (bins on data values, rare interleavings, …), a reasonable cost should therefore leave random blocks in the plan.

**But there are two real risks:**

1. **The cost is too high compared with what the block brings.** The agent then avoids the block even where it is the only way to finish. Already seen on this FIFO:
   - After `BASELINE` reached 62–63 bins, the agent refused another random block for the last bins and repeated `WRITE` ×10, which can never hit them. It ran out of budget (cost 0.25 / 0.5 runs, §9 sweep).
   - On a DUT where random blocks matter, that would leave coverage holes.
   - In theory the closure bonus (+10 bins) outweighs a small cost, but the agent has to discover that first.
2. **Exploration (the bigger problem).**
   - Early in training the agent does not know yet which blocks are valuable. A cost makes it try random blocks less often, so it may never learn that they reach rare bins.
   - The best plan still exists, but the agent becomes less likely to find it.
   - This is a learning problem more than a maths problem, and it is exactly the failure that would hurt on a harder DUT.

**A design point:** the cost changes the goal. The agent then optimizes "coverage minus a penalty for randomness" instead of "close coverage with few tests". On this FIFO that happens to point at the ideal plan; on another DUT it could point the wrong way. (In reinforcement-learning terms, it is reward shaping that is not guaranteed to keep the best plan unchanged.)

**What we would do for a general method:**
- **Charge for things that really cost something in verification, not for "being random".**
  - Simulation time (`cycle_cost`) and the number of tests (`step_cost`, already 1 bin per test) are real costs on any DUT.
  - Random blocks are usually longer, so they pay more under `cycle_cost`, but only in proportion to their length. If they reach bins nothing else can, they are still worth it.
  - `cycle_cost` already exists and needs no code change. It is the more defensible choice for the report.
- **If `random_block_cost` is used, treat it as a tuning knob and always check that closure does not drop.** A cost that lowers closure is blocking something needed.
- **Optionally, start the cost at 0 and raise it during training** (a curriculum). The agent first learns what random blocks are good for, and only later learns to economize.

**For the report:** present `random_block_cost` as an experiment on this FIFO. It shows that the agent can trade random traffic for directed tests when both cover the same bins. The general recommendation is a cost on real resources (cycles and tests).

### 9.5 Results of experiment B (cost on random blocks, A2C)

**Set-up:** branch `feat/random-block-cost`. A2C with **all 9 actions**, step-2 reward, γ 0.99, `random_blocks: [BASELINE, RAND50]`, `random_block_cost` ∈ {0.25, 0.5, 1.0}, 3 seeds × 3,000 campaigns each. `best.pt` evaluated greedily on 300 unseen fake campaigns (2026-11-28).

| Cost per random block | Closed | Expected tests | Cycles | Random blocks in the plans |
|---|---|---|---|---|
| 0 (A2C, all 9 actions, `docs/results/a2c_vs_ddqn_results.md`) | 100% | 1.70 | 294 | ~96% |
| 0.25 | 100% | 1.72 | 301 | 92% |
| 0.5 | 100% | 2.01 | 301 | 63% |
| **1.0** | 99.6% | 2.12 | **152** | **0%** |
| *Forbidden instead of costed (Trial 2, §6)* | 99.9% | **1.04** | **82** | 0% |

Per seed (tests / cycles / random share):

| Cost | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| 0.25 | 1.72 / 311 / 100% | 1.71 / 294 / 88% | 1.73 / 298 / 89% |
| 0.5 | 1.72 / 311 / 100% | 1.95 / 259 / 40% | 2.35 / 333 / 50% |
| 1.0 | 2.28 / 137 / 0% (99.0% closed) | 2.09 / 158 / 0% (99.7%) | 2.00 / 160 / 0% (100%) |

**Plans learned (greedy, `best.pt`):**
- Cost 0.25: `BASELINE` ×10, or `BASELINE` with a `WRITE` every 4th block. Almost the same as no cost.
- Cost 0.5: one seed `BASELINE` ×10; two seeds alternate `BASELINE` and `WRITE` (`BASELINE WRITE BASELINE WRITE …`).
- Cost 1.0: no random block at all, in two directed tests, e.g. seed 2:
  ```text
  test 1: RESET_TRAFFIC WRITE READ WRITE_READ IDLE RESET_TRAFFIC RESET_TRAFFIC WRITE READ WRITE_READ
  test 2: IDLE WRITE IDLE WRITE_READ IDLE WRITE IDLE WRITE_READ IDLE WRITE
  ```

**What it shows:**
1. **The cost works like a dial.** The share of random blocks falls from ~90% (0.25) to ~60% (0.5) to **0%** (1.0). At cost 1.0 the agent gives up random traffic **by itself**, with all 9 actions available.
2. **Cost 1.0 halves the cycles** compared with no cost (152 vs 294), with directed plans of the same style as Trial 2.
3. **But it needs ~2 tests instead of ~1.7 (no cost) or 1.04 (Trial 2).** On the main metric (tests), cost 1.0 is *worse* than no cost. The reason is the price list in the reward:
   - an extra test costs `step_cost` = 1 bin;
   - a plan of 10 random blocks costs 10 bins.
   So with cost 1.0, two directed tests are cheaper for the agent than one test with random traffic. The agent did exactly what the reward asked. Getting one directed test needs the agent to pack all bins into one plan, which Trial 2 learned but the costed runs did not (yet) within 3,000 campaigns.
4. **The risk from §9.4 showed up, in a small way:** at cost 1.0, 4 of 900 campaigns did not close (seed 0: 3, seed 1: 1). With random blocks too expensive, the agent had no fallback when its directed plans missed a bin.
5. **0.5 is the worst setting:** it changes the plans without making them better (2.01 tests, the same cycles as no cost) and was the most unstable during training (validation jumping between 14% and 100%).
6. **Cost 0.25 is too small to matter.**

**Conclusion for the report:** a cost on random blocks can make the agent drop them by itself (at 1.0), and cycles halve. But the result depends on how that cost compares with the price of a test, and it never matched forbidding the blocks (Trial 2: 1 test, 82 cycles). The cost is a sensitive knob; §9.4's recommendation (cost on real resources, `cycle_cost`, experiment B2) still stands.

**Data** (git-ignored): `fifo_rl/runs/campaign/a2c_cost/cost{0.25,0.5,1.0}_seed{0,1,2}/` (training) and `evalfake300_cost*_seed*/` (evaluation). Reproduce one run:

```bash
python -m scripts.run_campaign train --agent a2c --reward-mode action --gamma 0.99 --random-block-cost 1.0 \
       --seed 0 --out runs/campaign/a2c_cost/cost1.0_seed0
python -m scripts.run_campaign eval --agent a2c --checkpoint runs/campaign/a2c_cost/cost1.0_seed0/best.pt \
       --eval-campaigns 300 --reward-mode action --gamma 0.99 --random-block-cost 1.0 --seed 0 \
       --out runs/campaign/a2c_cost/evalfake300_cost1.0_seed0
```

## 10. Limits and follow-ups

- Trial 1 was evaluated on the fake FIFO only. Trial 2 was also checked on Questa (§6.2).
- Is removing the random blocks fair? See §8. Options: keep all blocks but give random blocks a cost (§9 B), or train in stages (directed blocks first, then add random ones).
- Trial 2 wall time vs `FIFO_test`: needs a repeated, interleaved timing before saying "faster" (§6.2).
- DDQN with the same 7 actions: §9 A.
- One setting only (default A2C hyperparameters). A larger `ent_coef` or a smaller `a2c_lr` might reduce the collapses.
- Not tried for DDQN. A fair "with vs without `BASELINE`" comparison would remove it for both agents.
- Possible next experiments: no `BASELINE` together with a small `cycle_cost`, and a richer coverage model where repeated random traffic cannot close.

## 11. Reproduce

**Data** (git-ignored, only on the training PC):

| What | Folder under `fifo_rl/runs/campaign/` |
|---|---|
| Trial 1 training | `a2c_nobaseline/train_seed{0,1,2}/` (`eval.csv`, `tests.csv`, `best.pt`, `last.pt`) |
| Trial 1 evaluations | `a2c_nobaseline/evalfake300_{best,last}[_sampled]_seed{0,1,2}/`; leaked sampled runs: `LEAKED_evalfake300_*` |
| Trial 2 training | `a2c_no_baseline_rand50/train_seed{0,1,2}/` |
| Trial 2 evaluations | `a2c_no_baseline_rand50/evalfake300_{best,last}_{greedy,sampled}_seed{0,1,2}/` |
| Trial 2 on Questa | `a2c_no_baseline_rand50/questa_best_seed{0,1,2}/` (per-test files under `runs/questa/tests/`) |

**Scripts** (kept outside the repo; copy each into a file and run it from `fifo_rl/`). Both patch A2C's `legal_mask` at runtime, so the repo stays unchanged.

`a2c_forbid.py`: training, then fake-FIFO evaluation (greedy and sampled, `best.pt` and `last.pt`):

```bash
python a2c_forbid.py <seed> runs/campaign/a2c_nobaseline BASELINE                 # Trial 1
python a2c_forbid.py <seed> runs/campaign/a2c_no_baseline_rand50 BASELINE RAND50  # Trial 2
```

```python
import sys

sys.path.insert(0, ".")

import fifo_rl.agents.a2c as a2c  # noqa: E402
from fifo_rl.config import load_config  # noqa: E402
from fifo_rl.evaluation import GreedyWrapper  # noqa: E402
from fifo_rl.plan.actions import ACTION_INDEX  # noqa: E402
from scripts import run_campaign  # noqa: E402

seed, root, names = int(sys.argv[1]), sys.argv[2], sys.argv[3:]
FORBIDDEN = [ACTION_INDEX[n] for n in names]
_original = a2c.legal_mask


def legal_mask_forbidden(states, n_actions, end_action=a2c.END_TEST_ID):
    mask = _original(states, n_actions, end_action)
    for idx in FORBIDDEN:
        mask[..., idx] = False
    return mask


a2c.legal_mask = legal_mask_forbidden  # used by act() and learn() through masked_logits

cfg = load_config(overrides={"reward_mode": "action", "gamma": 0.99, "seed": seed, "n_campaigns": 3000})
out = f"{root}/train_seed{seed}"
run_campaign.train(cfg, out, a2c.A2CAgent)
ecfg = {**cfg, "eval_campaigns": 300}
for ck in ("best", "last"):
    for mode in ("greedy", "sampled"):
        agent = a2c.A2CAgent.load(f"{out}/{ck}.pt")
        player = (run_campaign.SampledPlay(agent, cfg["seed"] + run_campaign.EVAL_SEED_OFFSET) if mode == "sampled"
                  else GreedyWrapper(agent))
        s = run_campaign.evaluate(ecfg, f"{root}/evalfake300_{ck}_{mode}_seed{seed}", player)
        print(f"EVAL {ck} {mode} seed {seed}: closes {100 * s['closure_rate']:.1f}%, expected tests "
              f"{s['tests_charged']['mean']:.3f}, cycles {s['cycles_per_campaign']['mean']:.1f}, "
              f"blocks/test {s['blocks_per_test']['mean']:.2f}", flush=True)
```

`a2c_forbid_eval.py`: evaluate one checkpoint **with the mask kept**, on the fake FIFO or Questa:

```bash
python a2c_forbid_eval.py runs/campaign/a2c_no_baseline_rand50/train_seed0/best.pt greedy questa 10 0 \
       runs/campaign/a2c_no_baseline_rand50/questa_best_seed0 BASELINE RAND50
```

```python
import sys

sys.path.insert(0, ".")

import fifo_rl.agents.a2c as a2c  # noqa: E402
from fifo_rl.config import load_config  # noqa: E402
from fifo_rl.evaluation import GreedyWrapper  # noqa: E402
from fifo_rl.plan.actions import ACTION_INDEX  # noqa: E402
from scripts import run_campaign  # noqa: E402

ckpt, mode, launcher, n, seed, out = sys.argv[1:7]
FORBIDDEN = [ACTION_INDEX[b] for b in sys.argv[7:]]
_original = a2c.legal_mask


def legal_mask_forbidden(states, n_actions, end_action=a2c.END_TEST_ID):
    mask = _original(states, n_actions, end_action)
    for idx in FORBIDDEN:
        mask[..., idx] = False
    return mask


a2c.legal_mask = legal_mask_forbidden

overrides = {"reward_mode": "action", "gamma": 0.99, "seed": int(seed), "eval_campaigns": int(n)}
if launcher == "questa":
    overrides["questa_bin"] = "C:/questasim64_2024.1/win64"
cfg = load_config(overrides=overrides)
agent = a2c.A2CAgent.load(ckpt)
player = (run_campaign.SampledPlay(agent, cfg["seed"] + run_campaign.EVAL_SEED_OFFSET) if mode == "sampled"
          else GreedyWrapper(agent))
s = run_campaign.evaluate(cfg, out, player, launcher)
bad = {run_campaign.ACTIONS[i].name: s["action_counts"][run_campaign.ACTIONS[i].name] for i in FORBIDDEN}
print(f"{out}: closes {100 * s['closure_rate']:.1f}%, expected tests {s['tests_charged']['mean']:.3f}, "
      f"cycles {s['cycles_per_campaign']['mean']:.1f}, wall/campaign {s['wall_time_per_campaign_s']['mean']:.2f}s, "
      f"forbidden used {bad}", flush=True)
```

Do **not** use `python -m scripts.run_campaign eval --agent a2c` on these checkpoints: it does not know which blocks were forbidden, so it can play them (§5.2 note).

To keep this as a real feature later, add a config key (for example `a2c_forbid: [BASELINE, RAND50]`) that `legal_mask` reads at training and evaluation, instead of patching at runtime.
