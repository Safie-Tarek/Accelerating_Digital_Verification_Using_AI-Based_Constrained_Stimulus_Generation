# Trial: A2C with curriculum masking (idea F)

**Question.** A2C settles on `BASELINE` ×10, which is exactly constrained random (CRV). Forbidding `BASELINE` and `RAND50` gives a 1-test directed plan (`trial_a2c_without_baseline.md` §6), but leaves no random fallback. Can the agent learn the directed plan first and **keep it when the random blocks are allowed again**?

**Answer: yes, on the FIFO.**
- With the random blocks forbidden for the first 3,000 of 5,000 training campaigns, all 3 seeds ended with a directed plan, even though `BASELINE` and `RAND50` were allowed for the last 2,000.
- Questa: 30/30 campaigns closed, **1.0 run and 77 cycles** per campaign.
- That is the best result of the project, as good as forbidding the random blocks for good (1.0 run, 79 cycles), with the random blocks still available.

## 1. Set-up

- **Code:**
  - `A2CAgent.set_forbidden(ids)`: the forbidden blocks are masked in acting and learning, and saved in the checkpoint.
  - `run_campaign.py train --curriculum-campaigns N`: the blocks in `curriculum_blocks` (`BASELINE`, `RAND50`) are forbidden for the first N training campaigns, then allowed again.
  - At the switch, `best.pt` is kept as `best_phase1.pt` and the best score restarts. So `best.pt` below is always an agent that **may use every block**.
- **Training:** A2C with Jana's settings, step-2 reward, γ 0.99, `cycle_cost` 0, 3 seeds. Validation on 50 campaigns every 100.
- **Two runs:**
  - **F1000:** 3,000 campaigns, curriculum 1,000.
  - **F3000:** 5,000 campaigns, curriculum 3,000.
- **Evaluation:** the same protocol as every earlier A2C result: 300 unseen fake campaigns per seed (`--seed s`), and 10 Questa campaigns (`--seed 0`).
- **Check:** with the curriculum off, the new code replays experiment A's old run exactly (2,300 `tests.csv` rows, timing columns aside).

## 2. Results, fake FIFO (300 unseen campaigns × 3 seeds, greedy)

| Agent | Closed | Expected tests (s0 / s1 / s2) | Cycles (s0 / s1 / s2) | Random blocks |
|---|---|---|---|---|
| CRV (`BASELINE` ×10) | 100% | 1.76 (1.72 / 1.73 / 1.83) | 319 | 100% |
| A2C old (all blocks from the start), `best.pt` | 100% | 1.76 (1.72 / 1.73 / 1.83) | 319 | 100% |
| A2C, cycle cost 0.02 (exp. A) | 100% | 1.73 | 308 | 96% |
| A2C, train on the holes (B) | 100% | 1.71 | 299 | 98% |
| A2C, rare bins worth more (C) | 100% | 1.70 | 295 | 90% |
| F1000, `best.pt` (all allowed) | 100% | 1.62 (1.72 / 1.71 / 1.43) | 276 | 85% |
| **F3000, `best_phase1.pt`** (random still forbidden) | 99.3% | 1.20 (1.29 / 1.20 / 1.10) | 90 | 0% |
| **F3000, `best.pt` (all allowed)** | **100%** | **1.01 (1.01 / 1.02 / 1.01)** | **78 (78 / 79 / 78)** | **0%** |
| F3000, `last.pt` (all allowed) | 99.1% | 1.26 (1.29 / 1.48 / 1.01) | 92 | 0% |
| F3000, `best.pt` sampled | 97.8% | 1.74 (1.06 / 1.09 / 3.07) | 112 | 0% |
| *Jana: random forbidden all the way, `best.pt`* | *99.9%* | *1.04* | *82* | *0%* |

**F3000 plans (`best.pt`, the same in all 300 campaigns, 10 blocks, 77–79 cycles):**

| Seed | Plan |
|---|---|
| 0 | `RESET_TRAFFIC WRITE IDLE WRITE_READ IDLE WRITE READ WRITE_READ IDLE WRITE` |
| 1 | `RESET_TRAFFIC WRITE IDLE READ WRITE_READ IDLE WRITE WRITE_READ IDLE WRITE` |
| 2 | `RESET_TRAFFIC WRITE IDLE READ WRITE_READ IDLE READ WRITE WRITE_READ IDLE` |

## 3. Results, real Questa (10 campaigns, `--seed 0`)

| Agent | Closed | Runs per campaign (s0 / s1 / s2) | Cycles | Wall time per campaign | Tests passed |
|---|---|---|---|---|---|
| CRV (`BASELINE` ×10) | 10/10 | 2.0 | 362 | 14.0 s* | 20/20 |
| A2C old | 30/30 | 2.0 | 362 | 7.0 s | 60/60 |
| Cycle cost 0.02 (A) | 30/30 | 1.87 | 333 | 6.1 s | 56/56 |
| Train on the holes (B) | 30/30 | 2.0 | 351 | 7.7 s | 60/60 |
| Rare bins worth more (C) | 30/30 | 1.87 | 325 | 5.6 s | 56/56 |
| F1000 | 30/30 | 1.83 (2.0 / 1.6 / 1.9) | 313 | 6.2 s | 55/55 |
| **F3000** | **30/30** | **1.00 (1.0 / 1.0 / 1.0)** | **77** | **3.2 s** | **30/30** |
| *Jana, random forbidden* | *30/30* | *1.0* | *79* | – | – |
| `FIFO_test` (one long CRV run) | 10/10 | 1 | 379 needed, 10,200 simulated | 5.5 s | – |

\* The CRV row ran first after compiling and includes Questa's warm-up. Wall time is noisy; runs and cycles are exact (Questa = fake FIFO bin for bin).

## 4. What happened in training

| Seed | Phase 1: first 1-test validation | `best_phase1.pt` at | After the switch (campaigns 3,000–5,000) |
|---|---|---|---|
| 0 | 2,500 | 2,200 | 1.00 tests / 77 cycles at every validation |
| 1 | 3,000 | 2,800 | swings between 1.04 and 2.16 tests; `best.pt` at 4,400 (1.04) |
| 2 | 3,000 | 2,700 | 1.04 tests / 80–82 cycles at every validation |

- Every validation of phase 2 used 0% random blocks.
- **The agent did try the random blocks after the switch:**
  - they were 0.4–6% of the sampled training blocks in the first 100 campaigns, 0.1–0.7% later
  - the agent found them not worth it
  - their probability at the start of a campaign fell from 0.4–2.6% (`best_phase1.pt`) to under 0.1% (`best.pt`)
- **F1000 failed because phase 1 was too short.**
  - After 1,000 masked campaigns, 2 of 3 seeds had not closed coverage once in validation, and the third needed 2 tests.
  - With no strong directed plan to keep, they went back to `BASELINE` within 100–300 campaigns.
  - Jana's masked runs also needed 1,600–2,500 campaigns to find the 1-test plan.
- Seed 1's swings in phase 2 happen in greedy validation only; its plan has no random blocks. `best.pt` protects against them (seed 1's `last.pt`: 1.48 tests).

## 5. Why it works when A, B and C did not

- A, B and C changed the **reward**. `BASELINE` was still available from campaign 1, gave about 47 bins at once, and the policy settled on it before any directed plan was found.
- F changes **what the agent can try** while it learns, so it has to find the directed plan first. Once that plan closes coverage in 1 test, a `BASELINE` block can only make things worse: more cycles, and often a second test.
- So the small reward gap (about 0.7 bins between 1 and 1.76 tests) is enough to *keep* the plan, even though it was not enough to *find* it.

## 6. Trade-offs and caveats

| | F (curriculum) | Forbid random for good (Jana) | Old (all blocks from the start) |
|---|---|---|---|
| Questa | 1.0 run, 77 cycles | 1.0 run, 79 cycles | 2.0 runs, 362 cycles |
| Random blocks available at the end | yes | no | yes |
| Training campaigns needed | 5,000 (phase 1 ≥ ~2,500) | 3,000 | 500 |
| Extra knob | `curriculum_campaigns` (too short = failure, F1000) | – | – |

**Caveats:**
1. **The safety net is barely used.**
   - After the switch the random blocks start at a low probability, because they were never trained, and the agent tried them only rarely.
   - On the FIFO that's fine, since the directed blocks reach every bin.
   - Not shown: that the agent would learn to use `BASELINE` for a bin the directed blocks *cannot* reach. A test for that: remove a directed block that some bin needs, and check whether F then learns to use `BASELINE` for that bin.
2. **Phase 1 is expensive without a fake model.**
   - While the agent is still learning, a validation campaign that does not close plays all 30 tests.
   - On the fake FIFO that costs nothing. On iDMA with real Questa (about 3 s per test), thousands of phase-1 campaigns are not practical.
   - So F on iDMA needs either a surrogate, or a shorter phase 1 with a smaller budget per campaign.
3. **The agent learned one fixed plan, not a strategy** (the same as Jana's trial, §8.3). It plays the same 10 blocks in every campaign. The FIFO is easy enough that one plan closes everything.
4. **`curriculum_campaigns` needs care.** Its right value depends on how long the masked agent needs to find a closing plan, which is unknown for a new design. Watch the phase-1 validation and switch only after it closes in 1–2 tests.
5. **Greedy validation still swings** (seed 1), so keep using `best.pt`.

## 7. Follow-up checks

### 7.1 Wall time: F against one long constrained-random run (real Questa)

The same 10 campaigns, agents interleaved after a warm-up campaign, one test per campaign where possible. Reward mode `test` for everyone, so no per-block coverage.

| Agent | Closed in 1 run | Cycles | Wall time per campaign |
|---|---|---|---|
| **F3000 (3 seeds)** | **100%** | **77** | **3.1–3.3 s** |
| CRV, one test of 10 `BASELINE` | 40% | 362 | 6.1 s |
| CRV, one test of 20 `BASELINE` | 90% | 397 | 3.5 s |
| CRV, one test of 30 `BASELINE` | 100% | 541 | 3.1 s |
| CRV, one test of 60 `BASELINE` | 100% | 1081 | 3.0 s |
| `FIFO_test` (10,200 cycles) | 100% | 10,200 | 3.7 s |

On the fake FIFO (300 campaigns × 3 seeds), one long CRV test closes in a single run only 87% of the time at 20 blocks, 97% at 30 blocks and 100% at 60 blocks. F does it 98.8% of the time with 77 cycles.

- **Wall time is a tie.** About 3 s of every Questa run is start-up, so F's 7–14× fewer cycles don't show up as seconds on this small FIFO.
- **F wins on cycles and on runs** against CRV split into 10-block plans (1 run against 2, so 3.2 s against 6.1 s).
- The cycle saving should become a time saving on a design that is slower to simulate per cycle, or with one live Questa session.

### 7.2 The safety net: a bin that only `BASELINE` can reach

**Set-up:**
- `--forbidden-blocks [RESET_TRAFFIC]` for the whole of training. The bins `cx_empty <1,0,1>`, `<1,1,1>` and `cx_underflow <1,1,1>` need a reset cycle with `wr_en = 1`, so with `RESET_TRAFFIC` gone only `BASELINE` reaches them.
- Otherwise as F3000: `BASELINE` and `RAND50` forbidden for the first 3,000 of 5,000 campaigns, 3 seeds, 300 fake campaigns per seed.

| Agent | Closed | Final bins | Expected tests | Cycles | Random blocks |
|---|---|---|---|---|---|
| Phase 1 = random forbidden for good (`best_phase1.pt`) | **0%** | 54.7 (never above 61) | 30 | 1057 | 0% |
| **F, `best.pt`** | **100%** | 64 | **1.71** (1.63 / 1.66 / 1.83) | **293** | 88% |
| F, `last.pt` | 100% | 64 | 1.85 | 313 | 87% |
| *Reference: CRV (`BASELINE` ×10)* | 100% | 64 | 1.76 | 319 | 100% |
| *Hand-made: 1 `BASELINE` + 9 directed, then `BASELINE` ×10* | 100% | 64 | 1.84 | 231 | – |
| *Hand-made: 3 `BASELINE` + 7 directed, then `BASELINE` ×10* | 100% | 64 | 1.91 | 266 | – |
| *Hand-made: 1 `BASELINE` + 9 directed in every test* | – | – | 3.50 | 276 | – |

- **The safety net works.** Without random blocks the agent can never close (at most 61/64). Within 100 campaigns of `BASELINE` being allowed, all three seeds closed 100% of their validation campaigns.
- **But it falls back to mostly `BASELINE`.** Plans: seed 0 mixes `BASELINE` with `WRITE` / `READ` (1.63 tests, 256 cycles); seeds 1 and 2 play `BASELINE` ×10.
- **Here that's a reasonable choice, not a failure to use random "only where needed".**
  - The 3 missing bins are among the rarest for `BASELINE`: a block hits `<1,1,1>` only about 32% of the time. So closing them needs many `BASELINE` blocks, and a 10-block plan has no room for the 9-block directed part as well.
  - None of the hand-made mixes beats CRV on tests; they only trade tests for cycles. F ends slightly ahead of CRV on both (1.71 / 293 against 1.76 / 319).
- **Not shown:** that F uses random blocks *sparingly* when a little random is enough. That would need a bin that `BASELINE` reaches easily, or longer plans.

## 8. How to reproduce

```bash
cd fifo_rl
for s in 0 1 2; do
  python -m scripts.run_campaign train --agent a2c --reward-mode action --gamma 0.99 --n-campaigns 5000 \
      --curriculum-campaigns 3000 --seed $s --out runs/campaign/train_F3000_seed$s
  python -m scripts.run_campaign eval --agent a2c --checkpoint runs/campaign/train_F3000_seed$s/best.pt \
      --reward-mode action --gamma 0.99 --eval-campaigns 300 --seed $s --out runs/campaign/eval_F3000_seed$s
done
python -m scripts.run_campaign eval --agent a2c --checkpoint runs/campaign/train_F3000_seed0/best.pt \
    --reward-mode action --gamma 0.99 --launcher questa --eval-campaigns 10 --seed 0
```
