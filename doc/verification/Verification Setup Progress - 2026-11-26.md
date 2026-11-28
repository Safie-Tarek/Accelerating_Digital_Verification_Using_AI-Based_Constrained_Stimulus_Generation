# Verification Setup Progress

**Date:** 2026-11-26  
**Author:** Arsany

## Purpose

This note records the repository structure, RTL cleanup, and QuestaSim setup completed while preparing to verify the selected iDMA configuration before implementing the UVM environment.

## Architecture and source layout

The selected design is a 1D APB register frontend with an AXI backend, integrated by `rtl/idma_wrapper.sv`. The wrapper connects the register frontend, request FIFO, transfer ID generator, backend, and AXI read/write join.

The iDMA implementation and generation inputs are organized under `rtl/`. `rtl/generated/idma_generated.sv` is a bundled generated file containing multiple iDMA configurations. It is not, by itself, the complete integrated DUT: the wrapper and shared implementation modules are also required.

The UVM directory structure is scaffolded under `uv_tb/`:

- `top/`
- `interfaces/`
- `agents/apb_agent/` and `agents/axi_agent/`
- `env/`
- `reference_model/`
- `memory_model/`
- `tests/`
- `sequences/`
- `assertions/`

These directories are currently scaffolding; no UVM components or testbench top have been implemented. The `uv_tb/` directory is intentionally kept separate from the RTL/testbench source reorganization.

## RTL cleanup

The standalone generated RTL files that duplicated modules or packages in the generated bundle were removed. The bundle was kept to retain the other generated configurations. The legacy backend testbenches were retained and organized under `rtl/testbench/backend/`; the bundled testbench source is under `rtl/testbench/generated/`. The tiny `rtl/idma_desc64_top.sv` placeholder remains in place; it contains no module declaration.

During wrapper compilation, Questa reported an error at the `idma_busy_t` array declaration. The type references in `rtl/idma_wrapper.sv` were qualified as `idma_pkg::idma_busy_t`.

## QuestaSim setup

The required PULP dependency sources and headers were copied into `rtl/vendor/pulp/` so the compile setup does not rely on a local `.bender` checkout. Their original license files were retained, and the upstream revisions are recorded in `rtl/vendor/pulp/README.md`.

`sim/compile.f` lists the local dependency sources, bundled iDMA RTL, wrapper, transfer ID generator, and backend support RTL. Its paths are relative to the repository root. The intended command is:

```tcl
vlib work
vlog -sv -work work -f sim/compile.f
```

The root and `sim/.gitignore` files ignore generated QuestaSim libraries and artifacts, including `work/`, transcripts, logs, waveforms, and coverage databases. Questa `.mpf` files are GUI project settings; they are not needed for the command-line flow and should generally remain untracked unless shared GUI settings are desired.

## Compile result and limits

On 2026-11-26, QuestaSim 2021.1 compiled the bundled RTL and wrapper with **0 errors and 302 warnings** after the package qualification fix. That run compiled RTL; it did not elaborate the integrated wrapper or simulate a transfer.

After that successful run, `sim/compile.f` was updated to use root-relative paths and include the backend support files. The later RTL directory reorganization moved files from `src/` into `rtl/` and moved the generated bundle and retained testbenches into dedicated folders. The updated file list has **not yet been recompiled after the reorganization**.

There is no project UVM test top or wrapper smoke-test top yet, so there is no project test to run. The retained PULP testbenches also depend on PULP test support and job files that are not part of the current Questa file list. A small non-UVM wrapper smoke test is the next functional gate: program a transfer over APB, service AXI requests with a memory model, and check destination data and completion before starting UVM.

## RTL directory reorganization

The prior `src/` contents were merged into the RTL tree, preserving their functional grouping:

- `src/backend/` moved to `rtl/backend/`.
- `src/frontend/` moved to `rtl/frontend/`.
- `src/db/` moved to `rtl/db/`.
- `src/include/` was merged into `rtl/include/`.
- `src/idma_pkg.sv` moved to `rtl/idma_pkg.sv`.
- `rtl/idma_generated.sv` moved to `rtl/generated/idma_generated.sv`.
- Legacy testbench files were grouped under `rtl/testbench/backend/` and `rtl/testbench/generated/`.

The `uv_tb/` scaffold was left unchanged. `sim/compile.f` now points to the reorganized RTL paths; it has not yet been recompiled after these moves.

## Current readiness

- The `uv_tb/` folder structure exists, but its directories are empty.
- The generated RTL bundle and project wrapper remain in the repository; legacy testbench sources are grouped under `rtl/testbench/`.
- The compile file list is local to the repository and does not refer to `.bender`.
- The updated compile file list needs a fresh Questa compile after the reorganization.
- Wrapper elaboration and an end-to-end APB-to-AXI memory transfer have not yet been demonstrated.
- The UVM environment should begin after the wrapper smoke test passes.

## Reorganization update (2026-11-29)

The RTL source tree was consolidated under `rtl/`, and the previous `src/` directory was removed after its files were moved. The Questa file list and the repository/verification directory diagrams were updated to the new paths. The existing `uv_tb/` scaffold was left untouched. The compile file list has only been checked for path consistency; a Questa compile after the move is still pending.
