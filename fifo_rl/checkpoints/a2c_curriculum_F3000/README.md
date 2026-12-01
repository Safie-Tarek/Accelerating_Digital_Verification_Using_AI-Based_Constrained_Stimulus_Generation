# A2C curriculum (idea F, F3000) checkpoints

The run reported in [`docs/results/a2c_curriculum_masking.md`](../../../docs/results/a2c_curriculum_masking.md):
all 9 blocks, `BASELINE` and `RAND50` hidden for the first 3,000 of 5,000 campaigns.

| Seed | `best_phase1.pt` (random hidden) | `best.pt` (every block allowed) |
|---|---|---|
| 0 | campaign 2,200: 1.00 tests / 77 cycles | campaign 3,100: 1.00 tests / 77 cycles, 0% random |
| 1 | campaign 2,800: 1.04 / 79.6 | campaign 4,400: 1.04 / 80.8, 0% random |
| 2 | campaign 2,700: 1.04 / 80.1 | campaign 4,100: 1.04 / 79.6, 0% random |

(50-campaign validation numbers from `summary_phase1.json` / `summary.json`.)

`config.yaml` was written by an older version of the code, so it lacks newer keys
(`forbidden_blocks`, `ent_decay_campaigns`, warm-up). The A2C settings are the same as
the reproduce command in the results doc. Evaluation uses the block mask saved in the
checkpoint (empty after phase 2), so the current `forbidden_blocks: [BASELINE]` default does not
apply to it:

```bash
cd fifo_rl
python -m scripts.run_campaign eval --agent a2c \
    --checkpoint checkpoints/a2c_curriculum_F3000/seed0/best.pt \
    --reward-mode action --gamma 0.99 \
    --eval-campaigns 300 --seed 0 --out runs/campaign/eval_F3000_seed0
```
