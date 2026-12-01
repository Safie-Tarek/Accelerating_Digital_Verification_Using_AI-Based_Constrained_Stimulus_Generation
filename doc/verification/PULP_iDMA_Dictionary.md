# PULP iDMA — Complete Name, Variable & Register Dictionary

> **Reference Dictionary** — Every abbreviation, signal, parameter and register — in study-guide order.
>
> Full name · Meaning · Purpose · How it is used · Similar names · Differences
> DUT vs. testbench · Register vs. signal vs. parameter vs. type
>
> Companion to the *PULP iDMA Verification Project Study Guide*.

---

## Table of Contents

**Part I — iDMA Architecture & Naming**
- 1–5 · iDMA, DMA, Frontend, Midend, Backend, AXI

**Part II — Wrapper Parameters**
- 6–24 · DataWidth · AddrWidth · AxiIdWidth · UserWidth · TFLenWidth · StrbWidth · WSTRB · NumAxInFlight · BufferDepth · BurstLen · RequestFifoDepth · MemSysDepth · CombinedShifter · EnableCompute · RAWCouplingAvail · decouple_aw · HardwareLegalizer · RejectZeroTransfers · ErrorCap

**Part III — Request, Response & Handshake**
- 25–39 · idma_req_t · src_addr · dst_addr · length · user · opt · idma_rsp_t · valid · ready · VALID&&READY · backend_rsp_valid/ready · frontend_req_valid/ready · next_id

**Part IV — IDs, Busy & FIFO**
- 40–49 · next_id · completed_id · done_id · frontend_busy_stream · midend_busy · cc_stream_fifo_optimal_wrap · fifo_req_valid/ready · frontend_busy.buffer_busy · idma_busy_t

**Part V — Legalizer Internals**
- 50–52 · offset · tailer · shift

**Part VI — AXI Channels & Join**
- 53–89 · AR · R · AW · W · B channels and all per-channel signals · axi_rw_join · axi_req_t · axi_rsp_t

**Part VII — Clock, Reset & APB**
- 90–103 · clk_i · rst_ni · APB · paddr · pprot · psel · penable · pwrite · pwdata · pstrb · pready · prdata · pslverr · APB_complete

**Part VIII — UVM & Verification Terminology**
- 104–121 · DUT · UVM · sequence · sequencer · driver · monitor · analysis_port · scoreboard · reference model · golden reference · coverage · assertion · reset epoch · transfer_cfg_t · length_bytes · transfer_id · testcase_index · transaction_index
- 129 · Verification component summary table

**Part IX — Register Map**
- 122–123 · conf · status[0] · next_id[0] · done_id[0] · dst_addr[0/1] · src_addr[0/1] · length[0/1] · critical register relationships

**Part X — Similar Names, Mental Model & Quick Reference**
- 124–128 · Confusing pairs (next_id vs done_id, ARADDR vs AWADDR, RDATA vs WDATA, length/ARLEN/AWADDR/BurstLen/TFLenWidth, IDs, errors)
- 130 · Core mental model
- 131 · Final quick reference

---

## Part I — iDMA Architecture & Naming

### 1. `iDMA`

**Full name:** Intelligent Direct Memory Access

**Meaning:** A configurable DMA architecture from the PULP platform.

A normal DMA moves data between memory locations without requiring the CPU to copy every byte itself.

```text
CPU
 │  configure DMA
 ▼
DMA
 ├── read source memory
 └── write destination memory
```

The CPU does not have to perform: `read byte → write byte → read byte → write byte ...`

> **NOTE — Important distinction**
> `iDMA` is the **whole DMA architecture/project**. It is not the name of one register or one module.

### 2. `DMA`

**Full name:** Direct Memory Access

**Meaning:** Hardware mechanism that transfers data between memory/interfaces without requiring the CPU to perform every individual data transfer.

| Name | Meaning |
|---|---|
| DMA | General concept |
| iDMA | PULP's configurable DMA architecture |

### 3. Architectural Layers — `Frontend`

**Meaning:** The part of iDMA that receives/configures a transfer request. Your project uses the **register frontend**. It converts software register accesses into an internal DMA request.

```text
APB
 ↓
Register Frontend
 ↓
DMA Request
```

Frontend answers: *"What transfer does software want?"* It does not actually perform the memory copy.

### 4. `Midend`

**Meaning:** Transfer transformation layer between frontend and backend. Useful when a transfer is more complicated than a simple 1D copy.

```text
2D matrix
 ↓
Midend
 ↓
multiple 1D transfers
```

Your wrapper does **not** instantiate a midend. Therefore `midend_busy = 0`.

| Layer | Main job |
|---|---|
| Frontend | Receive/configure request |
| Midend | Transform request |
| Backend | Actually move data |

### 5. `Backend`

**Meaning:** The hardware responsible for executing the actual data movement. Your project uses `idma_backend_rw_axi`.

```text
request → legalize → AXI read → alignment → buffer
       → alignment → AXI write → completion
```

### 6. `idma_reg64_1d`

- `idma` = intelligent DMA
- `reg` = register frontend
- `64` = 64-bit address variant
- `1d` = one-dimensional transfer

Approximately: *PULP iDMA register frontend for 64-bit addressing and 1D transfers.*

> **NOTE — Important**
> This is a **module name**, not a register.

### 7. `idma_backend_rw_axi`

Breakdown: `idma` · `backend` · `rw` · `axi`.

`rw` = Read/Write (read source, write destination). `axi` = Advanced eXtensible Interface.

So: *iDMA read/write backend using AXI.*

### 8. `AXI`

**Full name:** Advanced eXtensible Interface. A bus/interface protocol from ARM's AMBA family. Your DMA uses AXI for the **data path**.

```text
APB → configuration/control
AXI → actual memory data movement
```

| APB | AXI |
|---|---|
| Advanced Peripheral Bus | Advanced eXtensible Interface |
| Control/configuration | High-performance data transfer |
| Used for registers | Used for memory |
| Simpler | More complex |
| Your DUT is APB slave | Your DUT is AXI master |

---

## Part II — Wrapper Parameters

### 9. `DataWidth`

**Value:** `DataWidth = 32` → 32 bits = 4 bytes per beat.

```text
31       24 23       16 15        8 7         0
┌───────────┬───────────┬───────────┬───────────┐
│  Byte 3   │  Byte 2   │  Byte 1   │  Byte 0   │
└───────────┴───────────┴───────────┴───────────┘
```

| Name | Meaning |
|---|---|
| `DataWidth` | Width of each AXI data beat |
| `TFLenWidth` | Width used to represent transfer length |

They happen to have the same numeric value, but they represent completely different things.

### 10. `AddrWidth`

**Value:** `AddrWidth = 64` → source and destination addresses are 64 bits wide.

```text
src_addr = 0x0000000000001000
```

| Name | Meaning |
|---|---|
| `DataWidth` | How many bits of data |
| `AddrWidth` | How many bits of address |

### 11. `AxiIdWidth`

**Value:** `AxiIdWidth = 1` → AXI ID field is one bit (0 or 1). The AXI ID identifies transactions and associates responses with requests.

> **NOTE — Important**
> `AxiIdWidth = 1` does **not** mean only one transfer can exist. It means the ID field itself contains one bit.

### 12. `UserWidth`

**Value:** `UserWidth = 1` → optional AXI USER sideband field is 1 bit wide.

### 13. `TFLenWidth`

**Full name:** Transfer Length Width. Value: `TFLenWidth = 32`.

Transfer length is expressed in **bytes**. Example: `length = 16` means transfer 16 bytes — **not** 16 AXI beats.

### 14. `StrbWidth`

**Full name:** Strobe Width. `StrbWidth = DataWidth / 8` → `32 / 8 = 4`.

One strobe bit controls one byte lane: 32-bit data = 4 bytes = 4 `WSTRB` bits.

### 15. `WSTRB`

**Full name:** Write Strobe (W from the AXI Write Data channel, STRB = Strobe).

`WSTRB` tells memory which byte lanes of `WDATA` are valid and should actually be written.

```text
WDATA = AABBCCDD, WSTRB = 1111  →  all four bytes written
WDATA = AABBCCDD, WSTRB = 0101  →  only enabled byte lanes written
```

| Name | Meaning |
|---|---|
| `WDATA` | Actual data |
| `WSTRB` | Which byte lanes of that data are valid |

### 16. `NumAxInFlight`

**Full name:** Number of AXI transactions in flight. Value: `NumAxInFlight = 3`.

"In flight" = a transaction has started but has not completely finished yet.

> **NOTE — Important difference**
> `NumAxInFlight` (AXI transaction concurrency) is **not** `RequestFifoDepth` (queued frontend requests).

### 17. `BufferDepth`

**Full name:** Data Buffer Depth. Value: `BufferDepth = 3`.

The backend's data buffer contains multiple byte-lane storage positions, part of the path between reading source data and producing destination writes.

### 18. `BurstLen`

**Full name:** Burst Length. Value: `BurstLen = 8`.

> **DECIDE — Do not confuse**
> `8 beats ≠ 8 bytes`. With `DataWidth = 32`, 1 beat = 4 bytes. An 8-beat full-width burst = 32 bytes when all beats are full-width.

### 19. `RequestFifoDepth`

**Full name:** Request FIFO Depth. Value: `RequestFifoDepth = 3`.

```text
Request 1 → [FIFO] → Backend
Request 2 → [FIFO]
Request 3 → [FIFO]
(4th request may have to wait)
```

### 20. `MemSysDepth`

**Full name:** Memory System Depth. Value: `MemSysDepth = 0` → no additional memory-system pipeline depth configured in this wrapper.

### 21. `CombinedShifter`

**Full name:** Combined Read/Write Shifter. Value: `CombinedShifter = 0` → separate alignment shifters are used.

```text
Read Shifter → Data Buffer → Write Shifter
```

### 22. `EnableCompute`

Value: `EnableCompute = 0` → no compute/data-transformation stage. Baseline behaviour:

```text
AA BB CC DD  →  DMA  →  AA BB CC DD
```

### 23. `RAWCouplingAvail`

**Breakdown:** RAW = Read-After-Write, Coupling, Avail = Available. Value: `RAWCouplingAvail = 1` → hardware for the option is available.

> **NOTE — Important**
> Available does not mean enabled for every transfer. The transfer configuration controls whether it is used.

### 24. `decouple_aw`

**Full name:** Decouple AW. `AW` = AXI Write Address channel. Controls whether the write-address path is decoupled from the corresponding read-side timing/coupling behaviour.

| Name | Meaning |
|---|---|
| `RAWCouplingAvail` | Is the hardware feature available? |
| `decouple_aw` | Transfer configuration option controlling how the transfer uses that behaviour. |

### 25. `HardwareLegalizer`

**Full name:** Hardware AXI Burst Legalizer. Converts a requested transfer into AXI transactions obeying AXI restrictions.

```text
Large DMA transfer → Legalizer → Burst 1, Burst 2, Burst 3
```

Handles restrictions such as burst length and 4 KiB boundaries.

### 26. `RejectZeroTransfers`

Value: `RejectZeroTransfers = 1` → a transfer with `length = 0` is rejected.

```text
zero-length request → reject/error completion → no AXI memory transaction
```

### 27. `ErrorCap`

**Full name:** Error Capability. Value: `ErrorCap = NO_ERROR_HANDLING` → optional interactive backend error-handling mechanism is disabled.

> **NOTE — Important**
> This does not mean AXI cannot return an error. AXI can still provide `OKAY`, `SLVERR`, `DECERR`. It means the optional iDMA error-handling mechanism is not enabled in this configuration.

---

## Part III — Request, Response & Handshake

### 28. `idma_req_t`

**Full name:** iDMA Request Type. SystemVerilog packed struct representing a DMA transfer request.

```text
idma_req_t
  ├── src_addr
  ├── dst_addr
  ├── length
  ├── user
  └── opt
```

*Request answers: "What transfer should the backend perform?"*

### 29. `src_addr`

**Full name:** Source Address. Starting byte address from which the DMA reads. Example: `src_addr = 0x1000`.

### 30. `dst_addr`

**Full name:** Destination Address. Starting byte address where the DMA writes. Example: `dst_addr = 0x2000`.

### 31. `length`

**Full name:** Transfer Length. Number of bytes transferred.

```text
src_addr = 0x1000
dst_addr = 0x2000
length   = 16         →  16 bytes
```

### 32. `user`

User-defined / user sideband information carried with a request.

| Name | Meaning |
|---|---|
| `UserWidth` | How wide the user field is |
| `user` | The actual field |

### 33. `opt`

**Full name:** Options. Contains configuration controlling *how* the backend performs the transfer.

```text
request
 ├── WHAT?
 │    ├── source
 │    ├── destination
 │    └── length
 └── HOW?
      └── options
```

### 34. `idma_rsp_t`

**Full name:** iDMA Response Type. Represents the response generated by the backend after processing a request.

```text
idma_req_t → backend → idma_rsp_t

REQ → "Please perform this transfer."
RSP → "The backend has completed/reported this transfer."
```

### 35. `valid`

**Meaning:** Sender currently has a valid transaction/payload available.

### 36. `ready`

**Meaning:** Receiver is able to accept the transaction.

### 37. `VALID && READY`

Fundamental ready/valid handshake. `VALID=1 READY=1` → transfer accepted on this clock edge.

> **NOTE — Important**
> `VALID=1 READY=0` does **not** mean transfer occurred. The sender must hold the transaction stable and wait.

### 38. `backend_rsp_ready`

Your wrapper sets `backend_rsp_ready = 1`. The response receiver is permanently ready:

```text
backend_rsp_valid && backend_rsp_ready  →  response accepted immediately
```

### 39. `backend_rsp_valid`

Means the backend has a valid response available. Together with `backend_rsp_ready`, means the backend response was accepted.

### 40. `frontend_req`

The actual DMA request generated by the register frontend, containing transfer information moving toward the backend.

### 41. `frontend_req_valid`

Means the frontend is presenting a valid DMA request.

### 42. `frontend_req_ready`

Means the downstream receiver (normally the request FIFO) is ready to accept the frontend request.

```text
frontend_req_valid && frontend_req_ready  →  request accepted into next stage
```

### 43. `next_id`

**Full name:** Next Transfer ID. Reading `next_id[0]` is a **side-effect read**: it launches a transfer.

```text
Read next_id[0]
       ↓
capture programmed configuration
       ↓
create transfer request
       ↓
assign transfer ID
       ↓
launch
```

> **DECIDE — Critical**
> It is **not an ordinary status read**. Do not accidentally read it twice. Two completed reads can represent two transfer launches.

---

## Part IV — IDs, Busy & FIFO

### 44. `completed_id`

**Full name:** Completed Transfer ID — the transfer ID associated with a completed backend response.

### 45. `done_id`

**Full name:** Done Transfer ID. Register exposed to software indicating the most recently completed transfer ID.

```text
next_id → launch ID
       ↓
DMA executes
       ↓
done_id → completed ID
```

### 46. `frontend_busy_stream`

Busy status associated with the frontend stream. Your wrapper has one logical stream: `stream 0`.

### 47. `midend_busy`

Indicates activity in the midend. Your wrapper has no midend, so `midend_busy = 0`.

> **NOTE — Important**
> Do not interpret this as "the whole DMA is idle." The backend can still be active.

### 48. `cc_stream_fifo_optimal_wrap`

A module name (`cc` · `stream` · `fifo` · `optimal` · `wrap`). Queues requests between frontend and backend.

### 49. `fifo_req_valid`

Means the FIFO currently has a valid request available for the backend.

### 50. `fifo_req_ready`

Means the backend is ready to accept the request coming from the FIFO.

```text
fifo_req_valid && fifo_req_ready  →  backend accepted a request from the FIFO
```

### 51. `frontend_busy.buffer_busy`

A field inside a busy/status structure. The study-guide equation is:

```text
frontend_busy.buffer_busy
    = backend_busy.buffer_busy | fifo_req_valid
```

> **NOTE — Key idea**
> Even if the backend itself is not currently busy, a request waiting in the FIFO means the system should still be considered busy.

### 52. `idma_busy_t`

**Full name:** iDMA Busy Status Type. Structure grouping busy information from different backend components: data buffer, read datapath, write datapath, legalizer, error handler, R-AW coupler.

---

## Part V — Legalizer Internals

### 53. `offset`

**Full name:** Byte Offset. Address's position relative to natural AXI word alignment. For 32-bit bus, possible offsets are 0, 1, 2, 3.

```text
0x1000 → offset 0
0x1001 → offset 1
0x1002 → offset 2
0x1003 → offset 3
```

### 54. `tailer`

Internal legalizer control information describing the final partial portion of a transfer after it is broken into bus-compatible pieces.

> **NOTE — Important**
> `tailer` is not the same as `length`. Length describes the total transfer; tailer describes the ending portion after splitting.

### 55. `shift`

Shift/alignment amount — how data must be shifted to align bytes correctly.

```text
offset → where the address is relative to alignment
shift  → how data must be repositioned to match that alignment
```

Exact encoding should be taken from the generated backend RTL.

---

## Part VI — AXI Channels & Join

### 56. AXI Channels Overview

```text
AR  ← Read Address
R   ← Read Data / Response
AW  ← Write Address
W   ← Write Data
B   ← Write Response
```

### 57. `AR` — Read Address Channel

Typical signals: `ARVALID`, `ARREADY`, `ARADDR`, `ARID`, `ARLEN`, `ARSIZE`, `ARBURST`.

### 58. `ARVALID`

**Full name:** Read Address Valid. DMA asserts it when presenting a valid read-address transaction.

### 59. `ARREADY`

**Full name:** Read Address Ready. Asserted by AXI slave/memory when it can accept the read address.

### 60. `ARADDR`

**Full name:** Read Address. Memory address from which data should be read.

### 61. `ARID`

**Full name:** Read Address ID. Identifies the AXI read transaction.

### 62. `ARLEN`

**Full name:** Read Burst Length. Represents number of beats in the burst **minus one**.

```text
ARLEN = 0  →  1 beat
ARLEN = 3  →  4 beats
```

> **DECIDE — Very important**
> `ARLEN` is **not** the byte length.

### 63. `ARSIZE`

**Full name:** Read Burst Size. Number of bytes per beat encoded as log2. For a 32-bit data bus: `ARSIZE = log2(4) = 2`. Conceptually: `2^ARSIZE` bytes/beat.

### 64. `ARBURST`

**Full name:** Read Burst Type. Describes how the address changes between beats. Common values: `FIXED`, `INCR`, `WRAP`. For normal memory copying, INCR is typically relevant.

### 65. `R` — Read Data Channel

Typical signals: `RVALID`, `RREADY`, `RDATA`, `RID`, `RRESP`, `RLAST`.

### 66. `RVALID`

Means the AXI slave is presenting valid read data.

### 67. `RREADY`

Means the DMA is ready to accept the read data.

### 68. `RDATA`

Actual data returned from memory. With `DataWidth = 32`, `RDATA` is 32 bits.

### 69. `RID`

Identifies which read transaction the returned data belongs to.

### 70. `RRESP`

Indicates the result of the AXI read. Typical values: `OKAY`, `SLVERR`, `DECERR`.

### 71. `RLAST`

Indicates the final beat of an AXI read burst.

```text
R beat 1 → RLAST=0
R beat 2 → RLAST=0
R beat 3 → RLAST=0
R beat 4 → RLAST=1
```

### 72. `AW` — Write Address Channel

Typical signals: `AWVALID`, `AWREADY`, `AWADDR`, `AWID`, `AWLEN`, `AWSIZE`, `AWBURST`.

### 73. `AWVALID`

DMA asserts it when presenting a valid write address transaction.

### 74. `AWREADY`

Memory asserts it when ready to accept the write address.

### 75. `AWADDR`

Destination address for the write burst.

### 76. `AWID`

Identifies the write transaction.

### 77. `AWLEN`

AXI encoded number of beats minus one. `AWLEN ≠ number of bytes`.

### 78. `AWSIZE`

Indicates bytes per write beat. For 32-bit bus: 4 bytes/beat.

### 79. `AWBURST`

Specifies how the write address changes from beat to beat.

### 80. `W` — Write Data Channel

Signals: `WVALID`, `WREADY`, `WDATA`, `WSTRB`, `WLAST`.

### 81. `WVALID`

Means the DMA is presenting valid write data.

### 82. `WREADY`

Means the memory system can accept the write data.

### 83. `WDATA`

Actual data being written to destination memory.

### 84. `WLAST`

Indicates the final beat of a write burst.

### 85. `B` — Write Response Channel

Signals: `BVALID`, `BREADY`, `BID`, `BRESP`.

### 86. `BVALID`

Means the memory system is presenting a valid write response.

### 87. `BREADY`

Means the DMA is ready to accept the write response.

### 88. `BID`

Identifies which write transaction the response belongs to.

### 89. `BRESP`

Indicates whether the write succeeded or encountered an AXI error. Typical values: `OKAY`, `SLVERR`, `DECERR`.

### 90. `axi_rw_join`

Combines the separate read and write interface paths into the top-level AXI interface.

```text
AR + R
      \
       axi_rw_join → AXI interface
      /
AW + W + B
```

> **NOTE — Important**
> This module does **not** perform the actual memory copy. It is interface plumbing.

### 91. `axi_req_t`

SystemVerilog type/structure grouping AXI request-side signals.

### 92. `axi_rsp_t`

Groups AXI response-side signals.

| Type | Carries |
|---|---|
| `axi_req_t` | Requests driven toward AXI slave |
| `axi_rsp_t` | Responses/data returned from AXI slave |

---

## Part VII — Clock, Reset & APB

### 93. `clk_i`

**Full name:** Clock Input. `clk` = clock, `i` = input. The clock used by DUT-facing interfaces.

### 94. `rst_ni`

**Full name:** Active-Low Reset Input. `rst` = reset, `n` = active-low/negative polarity, `i` = input.

```text
rst_ni = 0 → reset asserted
rst_ni = 1 → normal operation
```

The `n` convention usually indicates active-low (also: `rst_n`, `reset_n`, `irq_n`).

### 95. `APB`

**Full name:** Advanced Peripheral Bus (ARM AMBA). Your DMA uses APB for configuration/register access.

```text
Software → APB → iDMA registers
```

### 96. `paddr`

**Full name:** APB Address. Address of the register being accessed. Example: `paddr = 0x0D0` could select the lower destination-address register.

### 97. `pprot`

APB protection/control attributes associated with the transaction.

### 98. `psel`

Indicates the APB peripheral is selected.

### 99. `penable`

**Full name:** APB Enable / Access Phase Enable. Indicates the APB access phase.

```text
Setup:   PSEL=1, PENABLE=0
Access:  PSEL=1, PENABLE=1
```

### 100. `pwrite`

```text
pwrite = 1 → write
pwrite = 0 → read
```

### 101. `pwdata`

Data being written into the selected register.

### 102. `pstrb`

Indicates which byte lanes of `pwdata` are valid during an APB write.

| Signal | Protocol | Purpose |
|---|---|---|
| `pstrb` | APB | Byte enables for register writes |
| `WSTRB` | AXI | Byte enables for memory writes |

Do not mix them.

### 103. `pready`

Indicates the APB transfer can complete. Completion condition: `PSEL && PENABLE && PREADY`.

### 104. `prdata`

Data returned by the DUT during an APB read.

### 105. `pslverr`

Indicates an APB access error.

### 106. `APB_complete`

Derived verification condition:

```text
APB_complete = PSEL && PENABLE && PREADY
```

> **DECIDE — Important**
> Do not record an APB transaction merely because `PSEL = 1` or `PENABLE = 1`. It completes only when `PREADY` is also asserted.

---

## Part VIII — UVM & Verification Terminology

### 107. `DUT`

**Full name:** Design Under Test. The hardware block being verified. In this project: `DUT = idma_wrapper`.

### 108. `UVM`

**Full name:** Universal Verification Methodology. SystemVerilog verification methodology. Provides: sequence, sequencer, driver, monitor, agent, scoreboard, coverage, environment.

### 109. `sequence`

UVM object describing *what stimulus should happen*.

```text
write src_addr
write dst_addr
write length
read next_id
poll done_id
```

### 110. `sequencer`

Controls which sequence transaction is delivered to the driver.

### 111. `driver`

Converts a transaction object into actual interface signals.

```text
APB transaction object → APB driver → psel, penable, paddr, pwdata, ...
```

### 112. `monitor`

Observes interface activity. Represents what actually happened on the pins (vs. what a driver intended). Should publish only completed/accepted events.

### 113. `analysis_port`

UVM communication mechanism used by monitors to publish observed transactions to subscribers (scoreboard, coverage).

### 114. `scoreboard`

The component responsible for checking actual behaviour vs. expected behaviour.

```text
Expected: destination[0x2000] = AA
Actual:   destination[0x2000] = AA
→ PASS
```

### 115. `reference model`

Independent prediction model. Calculates what the destination memory *should* contain. Must not simply copy the DUT's internal algorithm.

> **DECIDE — Why independent?**
> If the DUT has a bug and the reference model copies the same bug, the scoreboard will report PASS incorrectly.

### 116. `golden reference`

Trusted expected result. In this project, the expected destination byte state calculated independently from source address, destination address, transfer length, and source snapshot.

### 117. `coverage`

Functional coverage — measures which important scenarios were actually exercised (alignment, transfer length, burst length, 4 KiB boundary, backpressure, FIFO occupancy, zero-length, R-AW coupling, reset).

| Scoreboard | Coverage |
|---|---|
| Was behaviour correct? | Did we test the scenario? |
| PASS/FAIL | Coverage percentage / bin hits |
| Functional checking | Verification completeness |

A test can pass while coverage remains poor.

### 118. `assertion`

Temporal/protocol property that automatically checks whether a required behaviour occurs.

```text
VALID=1 && READY=0  →  payload must remain stable
```

### 119. `reset epoch`

Identifier for the period of operation between resets.

```text
Epoch 0 → reset → Epoch 1
```

Prevents transactions before reset from being incorrectly matched with transactions after reset (important because transfer IDs can repeat/wrap).

### 120. `transfer_cfg_t`

Shared testbench structure describing the transfer being tested.

```text
src_addr
dst_addr
length_bytes
transfer_id
```

### 121. `length_bytes`

Explicitly tells the testbench that length represents bytes. Useful because AXI has several different length-related fields:

```text
length_bytes
ARLEN
AWLEN
ARSIZE
AWSIZE
```

These are **not interchangeable**.

### 122. `transfer_id`

Identifier assigned to a DMA transfer. Connects launch → backend activity → completion.

### 123. `testcase_index`

Index identifying the test case. **Testbench metadata**, not a DUT signal.

### 124. `transaction_index`

Index identifying a transaction inside the test. Testbench bookkeeping, not DMA configuration.

### 125. Verification Component Summary

| Name | Full meaning | Job |
|---|---|---|
| DUT | Design Under Test | Hardware being verified |
| UVM | Universal Verification Methodology | Verification framework |
| Driver | Signal driver | Drives DUT interface |
| Monitor | Protocol observer | Observes actual DUT behaviour |
| Sequencer | UVM sequencer | Controls transaction flow |
| Sequence | Stimulus description | Defines intended operations |
| Scoreboard | Result checker | Compares expected vs actual |
| Reference Model | Expected-behaviour model | Predicts correct result |
| Coverage | Functional coverage | Measures tested scenarios |
| Assertion | Temporal check | Detects protocol violations |
| Agent | Interface verification component | Groups sequencer/driver/monitor |

---

## Part IX — Register Map

### 126. `conf`

Configuration register, offset `0x000`. Contains transfer configuration/options controlling how the DMA should execute the transfer.

### 127. `status[0]`

Status register, stream 0, offset `0x004`. Provides status/busy information.

### 128. `next_id[0]`

Next Transfer ID register, stream 0, offset `0x044`. Reading it launches a transfer.

```text
read next_id[0]
       ↓
launch request
       ↓
return transfer ID
```

> **DECIDE — Special property**
> It is a **side-effect read**. A testbench must not casually read it.

### 129. `done_id[0]`

Completed/Done Transfer ID register, stream 0, offset `0x084`. Reports the most recently completed transfer ID.

```text
ID = read(next_id[0])
while read(done_id[0]) != ID:
    wait
```

### 130. `dst_addr[0]`

Destination address register — lower 32 bits, offset `0x0D0`.

### 131. `dst_addr[1]`

Destination address register — upper 32 bits, offset `0x0D4`. Together with `dst_addr[0]` forms the 64-bit destination address.

### 132. `src_addr[0]`

Source address register — lower 32 bits, offset `0x0D8`.

### 133. `src_addr[1]`

Source address register — upper 32 bits, offset `0x0DC`. Together with `src_addr[0]` forms the 64-bit source address.

### 134. `length[0]`

Transfer length register — lower 32 bits, offset `0x0E0`. For the baseline configuration, this is the practical length field.

### 135. `length[1]`

Transfer length register — upper 32 bits, offset `0x0E4`. For the baseline: `length[1] = 0`.

### 136. Critical Register Relationships

Do not memorize these registers independently. Understand their relationship.

#### Address registers

```text
dst_addr[1] : dst_addr[0]  →  64-bit destination
src_addr[1] : src_addr[0]  →  64-bit source
```

#### Length registers

```text
length[1] : length[0]  →  transfer length (length[1] = 0 in baseline)
```

#### Launch/completion registers

```text
next_id[0] → launch → transfer ID
                 ↓
             DMA executes
                 ↓
             done_id[0] → completion
```

---

## Part X — Similar Names, Mental Model & Quick Reference

### 137. `next_id` vs `done_id`

| Name | Meaning |
|---|---|
| `next_id` | ID associated with a newly launched transfer |
| `done_id` | ID associated with a completed transfer |

**NEXT → starting · DONE → finished**

### 138. `src_addr` vs `dst_addr`

| Name | Meaning |
|---|---|
| `src_addr` | Where data comes FROM |
| `dst_addr` | Where data goes TO |

### 139. `ARADDR` vs `AWADDR`

| Name | Meaning |
|---|---|
| `ARADDR` | AXI read address |
| `AWADDR` | AXI write address |

The first two letters tell you the AXI channel: `AR` = Read Address, `AW` = Write Address.

### 140. `RDATA` vs `WDATA`

| Name | Meaning |
|---|---|
| `RDATA` | Data coming FROM memory |
| `WDATA` | Data going TO memory |

### 141. `RVALID` vs `ARVALID`

| Signal | Meaning |
|---|---|
| `ARVALID` | Read **address** is valid |
| `RVALID` | Read **data** is valid |

The first is the request; the second is the response/data.

### 142. `AWVALID` vs `WVALID`

| Signal | Meaning |
|---|---|
| `AWVALID` | Write **address** is valid |
| `WVALID` | Write **data** is valid |

They belong to separate AXI channels and do **not** have to handshake in the same cycle.

### 143. `ARREADY` vs `RREADY`, `AWREADY` vs `WREADY`

| Signal | Meaning |
|---|---|
| `ARREADY` | Receiver accepts read address |
| `RREADY` | Receiver accepts read data |
| `AWREADY` | Receiver accepts write address |
| `WREADY` | Receiver accepts write data |

### 144. Length-Related Names — Very Important

| Name | Meaning |
|---|---|
| `length` | DMA transfer length in bytes |
| `length_bytes` | Testbench representation explicitly in bytes |
| `TFLenWidth` | Number of bits used to represent transfer length |
| `ARLEN` | AXI read burst length encoding |
| `AWLEN` | AXI write burst length encoding |
| `ARSIZE` | Bytes-per-read-beat encoding |
| `AWSIZE` | Bytes-per-write-beat encoding |
| `BurstLen` | Configured backend burst-length parameter |

```text
16-byte transfer on 32-bit bus:
16 bytes ÷ 4 bytes/beat = 4 AXI beats
ARLEN = 4 - 1 = 3

transfer length = 16 bytes
AXI beats       = 4
ARLEN           = 3
These are three different quantities.
```

### 145. Address-Related Names

| Name | Meaning |
|---|---|
| `AddrWidth` | Width of an address |
| `src_addr` | Starting source address |
| `dst_addr` | Starting destination address |
| `ARADDR` | AXI read address |
| `AWADDR` | AXI write address |
| `offset` | Byte offset/alignment information |

The DMA transfer configuration is `src_addr`, `dst_addr`, `length`. The AXI backend converts this into actual `ARADDR`, `ARLEN`, `ARSIZE`, ..., `AWADDR`, `AWLEN`, `AWSIZE`, ...

### 146. ID-Related Names

| Name | Meaning |
|---|---|
| `AxiIdWidth` | Width of AXI transaction ID |
| `ARID` | AXI read transaction ID |
| `RID` | ID returned with read data |
| `AWID` | AXI write transaction ID |
| `BID` | ID returned with write response |
| `next_id` | DMA transfer ID for a newly launched transfer |
| `completed_id` | Internal completed transfer ID |
| `done_id` | Software-visible completed transfer ID |
| `transfer_id` | Testbench representation of the DMA transfer ID |

> **DECIDE — Important**
> There are **different ID systems** here. Do not assume `ARID = transfer_id` or `AWID = transfer_id` unless the actual RTL establishes that relationship.

### 147. Error-Related Names

| Name | Meaning |
|---|---|
| `ErrorCap` | Error-handling capability configuration |
| `RRESP` | AXI read response |
| `BRESP` | AXI write response |
| `pslverr` | APB slave error |
| `SLVERR` | AXI slave error response |
| `DECERR` | AXI decode error response |

`pslverr` belongs to **APB**. `RRESP` / `BRESP` belong to **AXI**.

### 148. Core Mental Model

```text
                 SOFTWARE
                    │
                    │ APB
                    ▼
             idma_reg64_1d
             Register Frontend
                    │  frontend_req
                    ▼
             Request FIFO
                    │  fifo_req
                    ▼
          idma_backend_rw_axi
                    ▼
            Hardware Legalizer
          ┌─────────┴─────────┐
          ▼                   ▼
       AXI READ            AXI WRITE
       AR + R              AW + W + B
          │                   ▲
          ▼                   │
      Read Shifter            │
          ▼                   │
      Data Buffer             │
          ▼                   │
      Write Shifter ──────────┘
                    ▼
              Destination
                    ▼
              Completion
                    ▼
                done_id
```

```text
                    UVM TESTBENCH
          ┌──────────────┼──────────────┐
       APB Agent      AXI Agent      Scoreboard
          │              │              ▲
          ▼              ▼              │
         DUT ──────── Memory Service    │
          └────── AXI Activity ──────────┘
                                         ▲
                                   Reference Model
```

### 149. The Two-Question Model

> **CONFIRMED — APB vs AXI**
> **APB** → CONTROL THE DMA
> **AXI** → MOVE THE DATA

> **CONFIRMED — Frontend / Midend / Backend**
> **Frontend** → WHAT transfer is requested
> **Midend** → HOW a complex transfer is transformed (not present in your baseline)
> **Backend** → ACTUALLY execute the transfer

### 150. Final Quick Reference

```text
iDMA       = Intelligent Direct Memory Access
DMA        = Direct Memory Access
APB        = Advanced Peripheral Bus
AXI        = Advanced eXtensible Interface

REQ        = Request
RSP        = Response
CFG        = Configuration
ADDR       = Address
LEN        = Length
WIDTH      = Width
ID         = Identifier
VALID      = Sender has valid transaction
READY      = Receiver can accept transaction

AR         = Read Address
R          = Read Data/Response
AW         = Write Address
W          = Write Data
B          = Write Response

WSTRB      = Write Strobe
WDATA      = Write Data
RDATA      = Read Data
RLAST      = Read Last
WLAST      = Write Last

FIFO       = First-In, First-Out
DUT        = Design Under Test
UVM        = Universal Verification Methodology
RTL        = Register-Transfer Level

SRC        = Source
DST        = Destination
TF         = Transfer
LEN        = Length
OPT        = Options
R/W        = Read/Write
ND         = N-Dimensional
1D         = One-Dimensional
2D         = Two-Dimensional

R-AW       = Read / Address-Write coupling terminology
STRB       = Strobe
RESP       = Response
BUSY       = Active/not idle
```

### 151. The Decomposition Method

The key is not to memorize the abbreviations individually. **Always decompose the identifier.**

```text
frontend_req_valid
    =
frontend + req + valid
    ↓
"The frontend has a valid request."
```

```text
backend_rsp_ready
    =
backend + rsp + ready
    ↓
"The backend response receiver is ready to accept a response."
```

> **CONFIRMED — Best practice**
> Decomposition is far more useful when reading the RTL than memorizing hundreds of names.

---

*— End of Dictionary —*