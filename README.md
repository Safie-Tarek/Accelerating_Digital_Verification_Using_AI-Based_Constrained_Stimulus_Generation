# Accelerating Digital Verification Using AI-Based Constrained Stimulus Generation

This project accelerates functional verification by using a Reinforcement Learning (RL) agent to steer stimulus generation toward uncovered coverage bins, instead of relying on purely constrained-random stimulus. The agent and the UVM simulation communicate through a file-based loop: after each run the agent reads the coverage report, the last applied stimulus and the remaining run budget, then chooses the stimulus for the next run and is rewarded for new coverage gained.

Two agent architectures are implemented and compared: a value-based Double Deep Q-Network (DDQN) and an actor-critic model (A2C). Both are first developed and benchmarked on a UART pilot IP; the best-performing model is then carried to the main DUT, an AXI + DMA design (iDMA with an AXI interface), where RL-aided verification is compared against traditional constrained-random verification in coverage closure speed and simulation cost.

## Folder Structure

```txt
.
├── rtl/
│   ├── backend/                     # iDMA backend RTL and generation templates
│   ├── db/                          # iDMA configuration inputs
│   ├── frontend/                    # Frontend RTL and register-generation inputs
│   ├── generated/                   # Bundled generated iDMA RTL
│   ├── include/                     # iDMA and protocol headers
│   ├── testbench/
│   │   ├── backend/                 # Retained backend testbench tops
│   │   └── generated/               # Bundled generated testbench source
│   ├── vendor/pulp/                 # Pinned upstream RTL dependencies
│   ├── idma_pkg.sv
│   └── idma_wrapper.sv              # Project integration wrapper
├── uv_tb/                           # UVM environment scaffold (kept as-is)
├── sim/                             # Questa compile list and simulation setup
├── doc/verification/                # Verification plans and implementation notes
├── scripts/
├── AI/
├── results/
└── sw/
```
