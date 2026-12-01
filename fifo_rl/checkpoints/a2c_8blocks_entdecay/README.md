# A2C, 8 blocks (`BASELINE` never allowed), entropy decay over 1,500 campaigns

The current A2C default, reported in [`docs/results/trial_a2c_without_baseline.md`](../../../docs/results/trial_a2c_without_baseline.md)
(§3.3, §6). Copied from `runs/campaign/a2c_entdecay/decay1500_seed{0,1,2}/`; `last.pt` and `tests.csv`
are left out.

| Seed | `best.pt` at | Tests / cycles (50-campaign validation) | Random blocks (`RAND50`) |
|---|---|---|---|
| 0 | campaign 1,700 | 1.56 / 169.6 | 64% |
| 1 | campaign 2,300 | 1.54 / 167.5 | 64% |
| 2 | campaign 2,200 | 1.86 / 199.9 | 65% |

Trained with the current defaults:

```bash
cd fifo_rl
python -m scripts.run_campaign train --agent a2c --reward-mode action --gamma 0.99 --seed 0 \
       --out runs/campaign/a2c_entdecay/decay1500_seed0
python -m scripts.run_campaign eval --agent a2c --checkpoint checkpoints/a2c_8blocks_entdecay/seed0/best.pt \
       --reward-mode action --gamma 0.99 --eval-campaigns 300 --seed 0
```
