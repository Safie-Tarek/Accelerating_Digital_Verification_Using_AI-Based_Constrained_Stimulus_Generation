# DDQN, 8 blocks (`BASELINE` never allowed), tuned setting C

Setting C = the current DQN defaults (lr 1e-4, buffer 100,000, train every 4 steps, target sync
1,000, ε decay over 80,000 steps), reported in
[`docs/results/trial_a2c_without_baseline.md`](../../../docs/results/trial_a2c_without_baseline.md) §6.
Copied from `runs/campaign/ddqn_tune/C_steady_seed{0,1,2}/`; `last.pt` and `tests.csv` are left out.

| Seed | `best.pt` at | Tests / cycles (50-campaign validation) | Random blocks (`RAND50`) |
|---|---|---|---|
| 0 | campaign 2,900 | 2.06 / 205.1 | 41% |
| 1 | campaign 1,400 | 2.16 / 194.9 | 34% |
| 2 | campaign 1,700 | 2.12 / 207.6 | 40% |

```bash
cd fifo_rl
python -m scripts.run_campaign train --agent dqn --reward-mode action --gamma 0.99 --seed 0 \
       --out runs/campaign/ddqn_tune/C_steady_seed0
python -m scripts.run_campaign eval --agent dqn --checkpoint checkpoints/ddqn_8blocks_C/seed0/best.pt \
       --reward-mode action --gamma 0.99 --eval-campaigns 300 --seed 0
```
