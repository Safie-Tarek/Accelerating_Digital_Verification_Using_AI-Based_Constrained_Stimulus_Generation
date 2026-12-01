# Trials: A2C without the random blocks

> The team's A2C trials, 2026-11-27 to 2026-12-01. Short version. The full version with every table, per-seed detail and the original scripts: [`../archive/trial_a2c_without_baseline_full.md`](../archive/trial_a2c_without_baseline_full.md).
>
> **Current best A2C result:** curriculum masking (F), 1 Questa run and 77 cycles: [`a2c_curriculum_masking.md`](a2c_curriculum_masking.md). These trials explain why: with `BASELINE` available the agent copies constrained random whatever we tune, and curriculum learning is what works (§7).

## Summary

| A2C set-up | Fake FIFO: tests / cycles | Questa: runs / cycles | What the agent plays |
|---|---|---|---|
| Constrained random (`BASELINE` ×10), for comparison | 1.76 / 319 | 2.0 / 362 | – |
| All 9 blocks | 1.70 – 1.76 / 294 – 319 | 1.83 – 2.0 / 318 – 362 | copies constrained random |
| 8 blocks, no `BASELINE` (Trial 1, constant bonus) | 1.80 / 194 | – | `RAND50` + `WRITE` + `RESET_TRAFFIC` mix |
| **8 blocks + entropy decay (the current default)** | **1.65 / 179** | **1.80 / 194** | the same mix, more stable |
| 7 blocks, no `BASELINE` / `RAND50` (Trial 2) | 1.04 / 82 | 1.0 / 79 | a directed plan |
| *Curriculum (F), all 9 blocks at the end* | *1.01 / 78* | *1.0 / 77* | *a directed plan, 0% random* |
| *Tuned DDQN, 8 blocks* | *2.28 / 215* | *2.23 / 215* | *a random + directed mix* |

```mermaid
xychart-beta
    title "Cycles per campaign, fake FIFO (lower is better)"
    x-axis ["CRV", "9 blocks", "8 blocks", "8 + decay", "7 blocks", "Curriculum F"]
    y-axis "Cycles" 0 --> 350
    bar [319, 319, 194, 179, 82, 78]
```

## 1. Words used in this doc

| Word | Meaning |
|---|---|
| **Campaign** | One attempt to reach 64/64 bins, from 0 bins. Ends when all bins are covered or after 30 tests. |
| **Test** | One simulation (one Questa run): a plan of up to 10 blocks, then `END_TEST`. |
| **Block** | One piece of stimulus, e.g. `WRITE` = write for 10 cycles. 9 blocks exist. |
| **Random blocks** | `BASELINE` (70% write / 30% read / 10% reset, the constrained-random recipe) and `RAND50` (50% write / 50% read). `RESET_TRAFFIC` is random too, but it is the only way to 3 reset-only bins, so it always stays allowed. |
| **Expected tests** | Average tests per campaign; a campaign that never closes counts as 30. |
| **Greedy / sampled** | Greedy: always the most likely block (normal evaluation). Sampled: roll the policy's dice. |
| **`best.pt` / `last.pt`** | The checkpoint with the best validation / the final weights. |

Every result: 3 seeds × 3,000 training campaigns on the fake FIFO, step-2 reward, γ 0.99, evaluated on 300 unseen campaigns. Questa: 10 campaigns (`--seed 0`, the same as every other Questa table).

## 2. The question

With all 9 blocks, A2C settles on `BASELINE` ×10, which is exactly constrained random (CRV). Is `BASELINE` a shortcut that stops the agent from learning anything better? The trials remove the random blocks step by step:

```mermaid
flowchart LR
    A["All 9 blocks"] -->|"remove BASELINE"| B["8 blocks<br/>(Trial 1)"]
    B -->|"remove RAND50 too"| C["7 blocks<br/>(Trial 2)"]
    A -.->|"agent plays"| A1["BASELINE x10<br/>= CRV"]
    B -.->|"agent plays"| B1["RAND50 + WRITE +<br/>RESET_TRAFFIC mix"]
    C -.->|"agent plays"| C1["a directed plan<br/>1 run, 79 cycles"]
```

## 3. Trial 1: without `BASELINE` (8 blocks)

### 3.1 Results

| Agent | Closed | Expected tests | Cycles |
|---|---|---|---|
| CRV (`BASELINE` ×10) | 100% | 1.76 | 319 |
| A2C with `BASELINE`, `best.pt` | 100% | 1.70 | 294 |
| **A2C without `BASELINE`, `best.pt`** | **100%** | 1.80 | **194** |
| A2C without `BASELINE`, `last.pt` | 99.9% | 2.09 | 225 |

All 3 seeds learned the same recipe, repeated to fill the plan:

```text
RAND50 WRITE RAND50 RESET_TRAFFIC RAND50 WRITE RAND50 RESET_TRAFFIC RAND50 WRITE
```

Random traffic, fill toward full, random traffic, reset during traffic. **~40% fewer cycles than CRV, but slightly more tests.**

### 3.2 The problem: greedy play collapses

Greedy validation kept jumping between 100% and **0%** closure, while the agent barely changed:

```mermaid
flowchart TB
    P["At every plan position:<br/>RESET_TRAFFIC 20-30%, just below RAND50 (second choice)"]
    P --> S["Sampled play<br/>RESET_TRAFFIC appears in most tests"]
    P --> G["Greedy play<br/>always takes RAND50, never RESET_TRAFFIC"]
    S --> S1["the 3 reset-only bins are hit:<br/>closes 64/64"]
    G --> G1["stuck at 61/64,<br/>repeats the same plan for 30 tests: 0% closed"]
```

- A tiny update that moves `RESET_TRAFFIC` just above or just below `RAND50` flips greedy play between "always closes" and "never closes".
- With `BASELINE` available this was hidden: `BASELINE` includes 10% reset, so even greedy `BASELINE` ×10 closes.

### 3.3 The fix: entropy decay (now the default)

The entropy bonus rewards the agent for keeping its choices spread out. It is useful early (exploring), but with a constant bonus the agent never commits. **Entropy decay** lowers it from 0.01 to 0 over the first 1,500 campaigns: explore first, then commit.

| 8 blocks | `best.pt`: tests / cycles | `last.pt` | Drops to 0% after the decay ends |
|---|---|---|---|
| Constant bonus | 1.80 / 194 | 2.09 / 225 | yes, until the end |
| **Decay over 1,500 (default)** | **1.65 / 179** | 2.33 / 249 | **none** (worst check 82%) |
| Decay over 2,000 | 1.74 / 192 | 2.13 / 231 | none |
| *CRV* | *1.76 / 319* | | |

- **Greedy collapse fixed.** After the decay ends, no run drops to 0% again.
- **Best 8-block A2C:** 1.65 tests and 179 cycles, beating CRV on both (−6% tests, −44% cycles). All 3 seeds within 0.07 tests.
- **Not fixed:** `last.pt` is worse than `best.pt`; about 60–79% of the blocks are still `RAND50`.
- Adopted as the default: `ent_decay_campaigns: 1500`, `ent_coef_end: 0.0`.

## 4. Trial 2: without `BASELINE` and `RAND50` (7 blocks)

**Idea:** with `RAND50` also removed, no random block can be repeated. The ideal 1-test plan uses only the remaining blocks.

| | Fake FIFO: closed / tests / cycles | Questa: closed / runs / cycles |
|---|---|---|
| CRV | 100% / 1.76 / 319 | 10/10 / 2.0 / 362 |
| **7 blocks, `best.pt`** | **99.9% / 1.04 / 82** | **30/30 / 1.0 / 79** |
| `FIFO_test` (one long CRV run) | – | 10/10 / 1 / 379 needed, 10,200 simulated |

Plans learned (identical in all fake and Questa campaigns):

```text
seed 0:     RESET_TRAFFIC WRITE IDLE WRITE_READ IDLE WRITE READ WRITE_READ IDLE WRITE_READ      (71 cycles)
seeds 1, 2: RESET_TRAFFIC WRITE READ WRITE_READ IDLE RESET_TRAFFIC WRITE IDLE WRITE_READ IDLE   (83 cycles)
ideal:      WRITE IDLE READ WRITE_READ IDLE WRITE WRITE_READ IDLE RESET_TRAFFIC                 (67 cycles)
```

- Seeds 1 and 2 found **exactly the same plan** independently. It is what a verification engineer would write.
- **Slow start:** 0% greedy closure for the first 600–1,200 campaigns; the first 1-test plan came at 1,600–2,500 campaigns (~2 hours per seed).
- **Then stable:** a directed plan that closes once closes every time, so greedy play is safe and `last.pt` = `best.pt`.
- **Why it works:** directed blocks give the same bins every time, so the per-block reward is a clean signal the agent can climb.

## 5. Can the agent drop the random blocks by itself?

Trial 2 needs us to choose which blocks to remove. Three ways to let the agent decide, with all 9 blocks available:

```mermaid
flowchart LR
    Q["All 9 blocks available.<br/>Can the agent skip BASELINE by itself?"]
    Q --> C["5.1 A cost on random blocks"]
    Q --> D["5.2 Entropy decay"]
    Q --> N["5.3 Novelty bonus"]
    Q --> F["Curriculum (F):<br/>hide them first, allow later"]
    C --> C1["drops them at cost 1.0,<br/>but needs ~2 tests"]
    D --> D1["copies CRV: 100% BASELINE"]
    N --> N1["copies CRV: 79-100% BASELINE"]
    F --> F1["1 run, 77 cycles,<br/>0% random"]
```

### 5.1 A cost on random blocks

Each `BASELINE` or `RAND50` block pays a price, in bins.

| Cost per random block | Closed | Expected tests | Cycles | Random blocks in the plans |
|---|---|---|---|---|
| 0 | 100% | 1.70 | 294 | ~96% |
| 0.25 | 100% | 1.72 | 301 | 92% |
| 0.5 | 100% | 2.01 | 301 | 63% |
| 1.0 | 99.6% | 2.12 | **152** | **0%** |
| *Forbidden instead (Trial 2)* | *99.9%* | ***1.04*** | ***82*** | *0%* |

```mermaid
xychart-beta
    title "Share of random blocks in the plans vs cost per random block"
    x-axis ["cost 0", "0.25", "0.5", "1.0"]
    y-axis "Random blocks (%)" 0 --> 100
    line [96, 92, 63, 0]
```

- **The cost works like a dial:** at 1.0 the agent drops random blocks by itself and halves the cycles.
- **But it needs ~2 tests**, worse than no cost: 10 random blocks cost 10 bins, one more test costs only 1 bin, so two directed tests are "cheaper" for the agent.
- **Risk:** at cost 1.0, 4 of 900 campaigns did not close: random blocks became too expensive to use even as a fallback. On a design where random traffic is really needed, a cost could leave coverage holes.
- A cost changes the goal ("coverage minus a penalty for randomness"). A cost on real resources (`cycle_cost`, tests) is easier to defend. Off by default (`random_block_cost: 0`).

### 5.2 All 9 blocks with entropy decay

All 3 seeds play `BASELINE` ×10 in every test: exactly CRV (1.76 / 319), and perfectly stable. **Entropy decay helps the agent commit, not discover:** it commits even faster, to the first good-enough plan, which is `BASELINE`.

### 5.3 Novelty bonus (negative result)

Each chosen block earns an extra `novelty_beta / sqrt(N)`, where N counts how often the same (plan position, last 2 blocks, block) was chosen. Rare block orders earn more. The bonus fades to 0 over 1,500 campaigns.

| `novelty_beta` | `best.pt` tests / cycles (3 seeds) | `BASELINE` share in the plans |
|---|---|---|
| 0.02 | 1.68 – 1.85 / 287 – 327 | 88 – 95% |
| 0.05 | 1.72 – 1.90 / 298 – 311 | 79 – 100% |
| 0.1 | 1.68 – 1.73 / 289 – 314 | 88 – 100% |
| *Curriculum (F)* | *1.01 / 78* | *0%* |

- While the bonus was on, the agent did explore (`BASELINE` only 4–24% of blocks at campaigns 300–700), but **in 7,000+ campaigns that closed in one test, not one used only directed blocks.** Exploration never found the directed plan, so there was nothing to keep.
- **Why:** the directed plan only wins as a whole sequence of ~10 blocks. At every single step, one `BASELINE` block covers more new bins than any directed block, so the per-block reward points to `BASELINE` at every step. A bonus cannot fix that.
- The code is not on the main branches; it is kept in commit `98f4434` (branch `feat/a2c-novelty`).

## 6. A2C vs DDQN on the 8 blocks, both tuned

A fair comparison needs both agents tuned with similar effort, chosen on validation. A2C: 3 settings (§3.3). DDQN: 5 settings, because it has more knobs and its known weakness is instability.

| DDQN setting | Changes | Validation drops | End of training |
|---|---|---|---|
| A | learn every block, lr 5e-4 | 10–21 | **0% on all seeds** |
| B | learn every 4 blocks, lr 5e-4 | 13–23 | 38–72% closed |
| **C (chosen, now the DQN default)** | learn every 4 blocks, **lr 1e-4, `target_sync` 1000, buffer 100k** | **3–8** | **92–100% closed** |
| D | as B, ε decay 40k | 11–21 | keeps collapsing |
| E | as B, ε decay 160k | 14–20 | 34–82% |

| | Fake FIFO `best.pt`: closed / tests / cycles | Fake FIFO `last.pt` | Questa (same day): runs / cycles |
|---|---|---|---|
| **A2C, entropy decay** | **100% / 1.65 / 179** | **100% / 2.33 / 249** | **1.80 / 194** |
| DDQN, tuned (C) | 99.3% / 2.28 / 215 | 98.8% / 2.84 / 229 | 2.23 / 215 |
| CRV | 100% / 1.76 / 319 | | 2.0 / 362 |
| `FIFO_test` | | | 1 / 10,200 simulated |

- **Tuning fixed DDQN's collapse** (smaller, slower updates), but did not make its plans better.
- **A2C is better on every measure:** fewer tests, fewer cycles, 100% closure for both checkpoints, smaller spread between seeds.
- **Questa confirms the fake FIFO** (all tests passed, neither agent played `BASELINE`).
- **Wall time is noise:** single Questa runs took 1.6–7.4 s on that PC. `FIFO_test` is still fastest in seconds (one start-up). Compare runs and cycles, not seconds.

## 7. Lessons for the report

1. **`BASELINE` is a crutch.** With it, A2C is stable but lazy: it rediscovers CRV and stops.
2. **Agents first look for "one block repeated"** (`BASELINE` ×10, then `RAND50` ×10). That shortcut is the main thing that slows learning down.
3. **The action set matters as much as the algorithm.** The same A2C went from "copies CRV" (9 blocks) to "cheaper random mix" (8 blocks) to "near-ideal directed test" (7 blocks).
4. **Directed-only learning is slower** (1,600–2,500 campaigns to the first 1-test plan), but ends stable.
5. **Entropy decay helps the agent commit, not discover.** It fixed the greedy collapse on 8 blocks; on 9 blocks it commits to `BASELINE` faster.
6. **With `BASELINE` available, the agent copies CRV whatever we tune** (cost, entropy decay, novelty bonus): the per-block reward favours `BASELINE` at every step, so the problem is not only exploration.
7. **Curriculum learning is what works** ([`a2c_curriculum_masking.md`](a2c_curriculum_masking.md)): directed blocks first, random blocks later. The agent keeps the near-ideal directed plan (1 Questa run, 77 cycles) even when `BASELINE` is allowed again. It is a standard RL idea, not only "hiding the answer".
8. **A2C beats tuned DDQN** on the same 8 blocks, on tests, cycles and stability.
9. **Keep forbidden blocks masked at evaluation** (a never-trained block can still be sampled otherwise), and **keep `best.pt`** (`last.pt` is often worse).
10. **The reward does not ask for short plans:** every plan is 10 blocks. Reaching the ideal 67 cycles needs a reason to stop early (e.g. `cycle_cost`), a team decision.

## 8. Honest limits

1. **Hiding blocks uses knowledge of the answer.** We removed `BASELINE` and `RAND50` because we knew the ideal plan does not need them. The curriculum (F) softens this: the blocks come back and the agent decides.
2. **The agent learned one fixed test, not a strategy.** It plays the same plan in every campaign, and it is brittle when the start coverage changes ([`a2c_curriculum_masking.md`](a2c_curriculum_masking.md) §7.3).
3. **The FIFO covergroup is easy.** RL should help most where nobody knows the best test; this FIFO does not show that.
4. **Wall time is a tie.** Questa start-up (~3 s) dominates, so fewer cycles barely show in seconds.
5. **Why keep random blocks at all?** Constrained random is in the project's title; real covergroups have bins (data values, timing, interleavings) that a few directed blocks cannot reach; and for a new design nobody knows whether a directed-only plan exists. Random blocks are the safety net.

**Suggested wording for the report:**

> With random blocks available from the start, both A2C and DDQN settle for constrained-random-like plans. With a curriculum (directed blocks first, random blocks later), A2C discovers on its own a directed test that closes coverage in one simulation and ~77 cycles, close to the hand-written optimum (67), and keeps it when the random blocks return.

## 9. How to reproduce (from `fifo_rl/`)

Trials 1 and 2 were first run with a script that patched the mask at runtime (kept in the full version); `--forbidden-blocks` now does the same masking, so numbers may differ slightly. A forbidden list is saved in the checkpoint, so `eval` masks the same blocks.

```bash
# Trial 1: 8 blocks, constant bonus
python -m scripts.run_campaign train --agent a2c --reward-mode action --gamma 0.99 \
       --forbidden-blocks "[BASELINE]" --ent-decay-campaigns 0 --seed 0 --out runs/campaign/a2c_nobaseline/train_seed0
# 8 blocks + entropy decay (= the current defaults)
python -m scripts.run_campaign train --agent a2c --reward-mode action --gamma 0.99 --seed 0 \
       --out runs/campaign/a2c_entdecay/decay1500_seed0
# Trial 2: 7 blocks
python -m scripts.run_campaign train --agent a2c --reward-mode action --gamma 0.99 \
       --forbidden-blocks "[BASELINE,RAND50]" --ent-decay-campaigns 0 --seed 0 --out runs/campaign/a2c_no_baseline_rand50/train_seed0
# 5.1 cost on random blocks (all 9 blocks)
python -m scripts.run_campaign train --agent a2c --reward-mode action --gamma 0.99 \
       --forbidden-blocks "[]" --ent-decay-campaigns 0 --random-block-cost 1.0 --seed 0 --out runs/campaign/a2c_cost/cost1.0_seed0
# 5.2 all 9 blocks + entropy decay
python -m scripts.run_campaign train --agent a2c --reward-mode action --gamma 0.99 \
       --forbidden-blocks "[]" --seed 0 --out runs/campaign/a2c_9blocks_decay/seed0
# 6 tuned DDQN (setting C = the current DQN defaults)
python -m scripts.run_campaign train --agent dqn --reward-mode action --gamma 0.99 --seed 0 \
       --out runs/campaign/ddqn_tune/C_steady_seed0

# evaluation: 300 fake campaigns (add --sample for sampled play), then 10 Questa campaigns
python -m scripts.run_campaign eval --agent a2c --checkpoint <run>/best.pt --reward-mode action --gamma 0.99 \
       --eval-campaigns 300 --seed 0
python -m scripts.run_campaign eval --agent a2c --checkpoint <run>/best.pt --reward-mode action --gamma 0.99 \
       --launcher questa --eval-campaigns 10 --seed 0
```

Run folders (git-ignored, on the training PC) are listed in the full version. The checkpoints the demo uses are committed in `fifo_rl/checkpoints/` (`a2c_8blocks_entdecay/`, `ddqn_8blocks_C/`).
