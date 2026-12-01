# A2C with curriculum masking (idea F)

> **The current best A2C result of the project.** F closes all 64 bins in **1 Questa run and 77 cycles**. Constrained random (CRV) needs 2 runs and 362 cycles. The other A2C trials agree ([`trial_a2c_without_baseline.md`](trial_a2c_without_baseline.md) §7, lessons 6 and 7): with `BASELINE` available the agent copies CRV whatever we tune, and **curriculum learning is what works**.
>
> Short version. The full version with every table: [`../archive/a2c_curriculum_masking_full.md`](../archive/a2c_curriculum_masking_full.md).

## Summary

| | CRV (`BASELINE` ×10) | A2C, all blocks from the start | **F (curriculum)** |
|---|---|---|---|
| Questa runs per campaign | 2.0 | 2.0 | **1.0** |
| Cycles per campaign | 362 | 362 | **77** |
| Random blocks in the plan | 100% | 100% | **0%** |
| Campaigns closed on Questa | 10/10 | 30/30 | **30/30** |

- **Problem:** with every block allowed, A2C settles on `BASELINE` ×10. That is CRV, so the agent learns nothing new.
- **Idea F:** hide the random blocks (`BASELINE`, `RAND50`) for the first 3,000 of 5,000 training campaigns, then allow them again.
- **Result:** the agent learns a directed plan in phase 1 and **keeps it** in phase 2, with 0% random blocks, although `BASELINE` is available again.

## 1. The idea

Analogy: a student who finds a shortcut on day 1 never learns the real method. So we hide the shortcut until the method is learned, then give it back and let the student choose.

```mermaid
flowchart LR
    A["Phase 1<br/>campaigns 0 - 3,000<br/>BASELINE and RAND50 hidden"] --> B{"Switch at 3,000"}
    B -->|"save best_phase1.pt<br/>restart the best score"| C["Phase 2<br/>campaigns 3,000 - 5,000<br/>every block allowed"]
    C --> D["best.pt<br/>an agent that MAY use every block"]
    A -.->|"learns the FIFO:<br/>which block, in which order"| A
    C -.->|"tries the random blocks,<br/>finds them not worth it"| C
```

- **Phase 1:** only directed blocks (`RESET`, `IDLE`, `WRITE`, `READ`, `WRITE_READ`, `RESET_TRAFFIC`). The agent has to learn the right order.
- **Phase 2:** the random blocks come back. The agent compares them with its directed plan and decides.
- Because the best score restarts at the switch, `best.pt` is always an agent that was allowed to use every block.

## 2. Set-up

- A2C with the default settings of that time, step-2 reward (`--reward-mode action`), γ 0.99, `cycle_cost` 0, **all 9 blocks**, constant entropy bonus.
- 3 seeds. Validation on 50 campaigns every 100.
- Two runs: **F1000** (curriculum 1,000 of 3,000 campaigns) and **F3000** (curriculum 3,000 of 5,000).
- Evaluation: 300 unseen fake campaigns per seed, and 10 Questa campaigns (`--seed 0`, the same campaigns as every other Questa table).
- Code: `A2CAgent.set_forbidden()` masks blocks in acting and learning; `--curriculum-campaigns N` sets the phase length.

## 3. Results

**Fake FIFO** (300 unseen campaigns × 3 seeds, greedy):

| Agent | Closed | Expected tests | Cycles | Random blocks |
|---|---|---|---|---|
| CRV (`BASELINE` ×10) | 100% | 1.76 | 319 | 100% |
| A2C, all blocks from the start | 100% | 1.76 | 319 | 100% |
| A2C + reward ideas A / B / C (cycle cost, train on holes, rare bins worth more) | 100% | 1.70 – 1.73 | 295 – 308 | 90 – 98% |
| F1000 (`best.pt`) | 100% | 1.62 | 276 | 85% |
| F3000 end of phase 1 (`best_phase1.pt`, random still hidden) | 99.3% | 1.20 | 90 | 0% |
| **F3000 (`best.pt`, every block allowed)** | **100%** | **1.01** (1.01 / 1.02 / 1.01) | **78** | **0%** |
| *Random blocks hidden for good (trial 2)* | *99.9%* | *1.04* | *82* | *0%* |

**Real Questa** (10 campaigns, `--seed 0`):

| Agent | Closed | Runs per campaign | Cycles |
|---|---|---|---|
| CRV (`BASELINE` ×10) | 10/10 | 2.0 | 362 |
| A2C, all blocks from the start | 30/30 | 2.0 | 362 |
| A2C + ideas A / B / C | 30/30 | 1.87 – 2.0 | 325 – 351 |
| F1000 | 30/30 | 1.83 | 313 |
| **F3000** | **30/30** | **1.00** | **77** |
| *Random blocks hidden for good* | *30/30* | *1.0* | *79* |
| `FIFO_test` (one long CRV run) | 10/10 | 1 | 379 needed, 10,200 simulated |

```mermaid
xychart-beta
    title "Cycles per campaign on Questa (lower is better)"
    x-axis ["CRV", "A2C all blocks", "Ideas A/B/C", "F1000", "F3000"]
    y-axis "Cycles" 0 --> 400
    bar [362, 362, 333, 313, 77]
```

(Ideas A/B/C: the mean of 333, 351 and 325.)

## 4. The plan F learned

Every seed plays one fixed 10-block plan, the same in all 300 campaigns:

| Seed | Plan (`best.pt`) |
|---|---|
| 0 | `RESET_TRAFFIC WRITE IDLE WRITE_READ IDLE WRITE READ WRITE_READ IDLE WRITE` |
| 1 | `RESET_TRAFFIC WRITE IDLE READ WRITE_READ IDLE WRITE WRITE_READ IDLE WRITE` |
| 2 | `RESET_TRAFFIC WRITE IDLE READ WRITE_READ IDLE READ WRITE WRITE_READ IDLE` |

What the blocks do (seed 0):

```mermaid
flowchart LR
    R["RESET_TRAFFIC<br/>3 reset-only bins"] --> W1["WRITE<br/>fill: almostfull,<br/>full, overflow"]
    W1 --> I1["IDLE<br/>idle while full"]
    I1 --> WR1["WRITE_READ<br/>write + read at full"]
    WR1 --> I2["IDLE"]
    I2 --> W2["WRITE"]
    W2 --> RD["READ<br/>empty: almostempty,<br/>empty, underflow"]
    RD --> WR2["WRITE_READ<br/>write + read near empty"]
    WR2 --> I3["IDLE"]
    I3 --> W3["WRITE"]
```

It is what a verification engineer would write by hand: reset during traffic, fill, hold, empty, and the write/read corners at both ends. The hand-made ideal plan takes 67 cycles; F takes 77–79.

## 5. What happened in training

| Seed | First 1-test validation in phase 1 | `best_phase1.pt` at | Phase 2 (campaigns 3,000–5,000) |
|---|---|---|---|
| 0 | 2,500 | 2,200 | 1.00 tests / 77 cycles at every validation |
| 1 | 3,000 | 2,800 | swings between 1.04 and 2.16 tests; `best.pt` at 4,400 |
| 2 | 3,000 | 2,700 | 1.04 tests / 80–82 cycles at every validation |

- **Phase 2:** the agent did try the random blocks (0.4–6% of its sampled blocks at first), found them not worth it, and dropped them (under 0.1% probability at the end).
- **F1000 failed because phase 1 was too short.** After 1,000 masked campaigns, 2 of 3 seeds had never closed coverage in validation. With no strong directed plan to keep, they went back to `BASELINE` within 100–300 campaigns.
- So phase 1 must last until the directed plan is found: 1,600–2,500 campaigns on the FIFO.

## 6. Why F works when the other ideas did not

```mermaid
flowchart TB
    subgraph S1 ["Every block from the start (and ideas A, B, C)"]
        direction LR
        a1["BASELINE gives ~47 bins at once"] --> a2["the agent grabs it early"] --> a3["it never finds the directed plan"] --> a4["result = CRV<br/>2 runs, 362 cycles"]
    end
    subgraph S2 ["F: curriculum"]
        direction LR
        b1["only directed blocks"] --> b2["the per-block reward leads,<br/>step by step, to the directed plan"] --> b3["random blocks return:<br/>they can only add cycles or a test"] --> b4["the agent keeps its plan<br/>1 run, 77 cycles"]
    end
```

- Ideas A, B and C changed the **reward**. `BASELINE` was still there from campaign 1, and the agent settled on it before finding anything better.
- F changes **what the agent can try** while it learns. Once the directed plan closes in 1 test, a `BASELINE` block can only make things worse, so the small reward gap (about 0.7 bins) is enough to **keep** the plan, even though it was not enough to **find** it.

## 7. Follow-up checks

### 7.1 Wall time against one long CRV run (Questa)

| Agent | Closed in 1 run | Cycles | Wall time per campaign |
|---|---|---|---|
| **F3000** | **100%** | **77** | **3.1–3.3 s** |
| CRV, one test of 10 `BASELINE` | 40% | 362 | 6.1 s |
| CRV, one test of 30 `BASELINE` | 100% | 541 | 3.1 s |
| `FIFO_test` (10,200 cycles) | 100% | 10,200 | 3.7 s |

- **Wall time is a tie.** About 3 s of every Questa run is start-up, so F's 7–14× fewer cycles do not show as seconds on this small FIFO.
- F wins on runs and cycles. The cycle saving should become a time saving on a slower design or with one live Questa session.

### 7.2 The safety net: a bin only `BASELINE` can reach

Set-up: `RESET_TRAFFIC` forbidden for the whole training, so 3 bins can only be reached with `BASELINE`.

| Agent | Closed | Expected tests | Cycles | Random blocks |
|---|---|---|---|---|
| Random blocks hidden for good (`best_phase1.pt`) | **0%** (never above 61/64) | 30 | 1,057 | 0% |
| **F (`best.pt`)** | **100%** | 1.71 | 293 | 88% |
| CRV | 100% | 1.76 | 319 | 100% |

- **The safety net works.** Without random blocks the agent can never close. After the switch, F closes 100%.
- **But it falls back to mostly `BASELINE`.** Here that is reasonable: the 3 missing bins are rare for `BASELINE`, so many `BASELINE` blocks are needed, and there is no room left for the directed part.

### 7.3 Does F adapt to coverage it starts with?

Set-up: every evaluation campaign starts after a warm-up of a few blocks (not counted), so some bins are already covered. **Blind F** = replay F's own empty-start plan, whatever is covered.

| Start | F | Blind F | Random hidden for good | CRV |
|---|---|---|---|---|
| empty | 100% / 1.01 | 100% / 1.01 | 99.3% / 1.20 | 100% / 1.76 |
| after 1–3 × `BASELINE` | **22–24%** / 23.3–24.1 | 100% / 1.0 | **55–58%** / 14.6–15.6 | 100% / 1.55–1.72 |
| after 1 × `WRITE` | **67%** / 11.0 | 100% / 1.01 | **66%** / 11.8 | 100% / 1.76 |

Cells: closed / expected tests.

- **F is brittle when the start changes.** It was only trained from empty coverage, so states like "half the bins already covered" are new to it.
- **Not caused by the curriculum:** the agent with random blocks hidden for good is brittle too.
- **But on the FIFO it does not matter:** blind F is perfect from every start, because its plan covers all 64 bins anyway.

### 7.4 Training on varied starts (F + B)

Set-up: as F3000, plus `--warmup-max-blocks 4`: every training and validation campaign starts after 0–4 random blocks.

| Agent | Robust to the start | Expected tests | Cycles | Questa (from empty) |
|---|---|---|---|---|
| F | no (closes 20–67%) | **1.01** | **78** | 1.0 run, 77 cycles |
| F + varied starts (`best.pt`) | yes (100%) | 1.47 – 1.72 | 255 – 305 | 1.80 runs, 314 cycles |
| Varied starts, random hidden (`best_phase1.pt`) | yes (95–100%) | 1.67 – 3.28 | 124 – 226 | 1.67 runs, 124 cycles |
| CRV | yes | 1.53 – 1.76 | 277 – 319 | 2.0 runs, 362 cycles |

- **Varied starts fix the brittleness:** both new agents close 95–100% from every start, even kinds of start they never trained on.
- **But F + varied starts falls back to `BASELINE`** (90% of its blocks): with varied starts, phase 1 learned more slowly, and 3,000 campaigns were too short again (like F1000).
- **No agent is best on everything yet.** On the FIFO, F (or blind F) is still the best plan from every start.

## 8. Trade-offs and caveats

| | F (curriculum) | Random hidden for good | All blocks from the start |
|---|---|---|---|
| Questa | 1.0 run, 77 cycles | 1.0 run, 79 cycles | 2.0 runs, 362 cycles |
| Random blocks available at the end | yes | no | yes |
| Training campaigns | 5,000 (phase 1 ≥ ~2,500) | 3,000 | 500 |
| Extra knob | `curriculum_campaigns` | – | – |

1. **We guide the agent in phase 1** (curriculum learning, a standard RL technique). The agent still decides by itself in phase 2.
2. **Phase 1 length matters:** too short and the agent falls back to `BASELINE` (F1000). For a new design the right length is unknown: watch phase-1 validation and switch only after it closes in 1–2 tests.
3. **Phase 1 is expensive without a fast model.** It needs thousands of campaigns: free on the fake FIFO, not practical on real Questa (~3 s per test) for iDMA.
4. **One fixed plan, not a strategy.** The FIFO is small enough that one plan closes everything; F is brittle when the start coverage changes (§7.3).
5. **Keep `best.pt`:** greedy validation can still swing (seed 1).

## 9. Where F stands among all A2C results

| A2C set-up | Fake FIFO: tests / cycles | Questa: runs / cycles | Source |
|---|---|---|---|
| All 9 blocks from the start | 1.70 – 1.76 / 294 – 319 (copies CRV) | 1.83 – 2.0 / 318 – 362 | [`a2c_vs_ddqn_results.md`](a2c_vs_ddqn_results.md) |
| 9 blocks + entropy decay | 1.76 / 319 (copies CRV) | – | trial doc §5.2 |
| 9 blocks + novelty bonus | 1.68 – 1.90 / 287 – 327 (mostly CRV) | – | trial doc §5.3 |
| 8 blocks (`BASELINE` never allowed) + entropy decay, **the current default** | 1.65 / 179 | 1.80 / 194 | trial doc §3.3, §6 |
| 7 blocks (`BASELINE`, `RAND50` never allowed) | 1.04 / 82 | 1.0 / 79 | trial doc §4 |
| **F: curriculum, all 9 blocks** | **1.01 / 78** | **1.0 / 77** | this doc |

(Trial doc = [`trial_a2c_without_baseline.md`](trial_a2c_without_baseline.md).)

**Open:** since 2026-11-30 the team rule is that `BASELINE` is never one of the agent's actions (`forbidden_blocks: [BASELINE]`). F on that 8-block set (`RAND50` hidden in phase 1, then allowed) has not been run yet. F's final plan uses 0% `BASELINE`, so the result is expected to be similar.

## 10. How to reproduce

The trained F3000 checkpoints (3 seeds, `best.pt` and `best_phase1.pt`) are saved in [`fifo_rl/checkpoints/a2c_curriculum_F3000/`](../../fifo_rl/checkpoints/a2c_curriculum_F3000/README.md), so you can evaluate them without retraining.

The defaults changed after F was run (8 blocks, entropy decay), so the extra flags below are needed to get the results above:

```bash
cd fifo_rl
for s in 0 1 2; do
  python -m scripts.run_campaign train --agent a2c --reward-mode action --gamma 0.99 --n-campaigns 5000 \
      --curriculum-campaigns 3000 --forbidden-blocks "[]" --ent-decay-campaigns 0 \
      --seed $s --out runs/campaign/train_F3000_seed$s
  python -m scripts.run_campaign eval --agent a2c --checkpoint runs/campaign/train_F3000_seed$s/best.pt \
      --reward-mode action --gamma 0.99 --eval-campaigns 300 --seed $s --out runs/campaign/eval_F3000_seed$s
done
python -m scripts.run_campaign eval --agent a2c --checkpoint runs/campaign/train_F3000_seed0/best.pt \
    --reward-mode action --gamma 0.99 --launcher questa --eval-campaigns 10 --seed 0
```

- Add `--warmup-max-blocks 4` for F + varied starts (§7.4).
- Add `--forbidden-blocks "[RESET_TRAFFIC]"` instead of `"[]"` for the safety-net check (§7.2).
