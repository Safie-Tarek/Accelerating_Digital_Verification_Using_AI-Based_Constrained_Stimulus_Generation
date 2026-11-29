# Shared Interfaces and Contracts

**Status:** Living draft — RTL-confirmed facts are recorded below; shared decisions are updated as implementation progresses.

**Scope:** Baseline verification of the project `idma_wrapper` for one-dimensional APB-configured memory-to-memory transfers.

This is a living document, not a complete design specification that must be settled before work begins. It records RTL facts and the minimum agreements needed where components connect. Each component owner is responsible for internal design choices and APIs used only inside that component. Owners propose any interface that other components depend on; once agreed, its externally visible shape and behavior are recorded here. Update the document as those boundaries become clear.

## 1. RTL-confirmed DUT baseline

### 1.1 Integration and roles

`rtl/idma_wrapper.sv` integrates:

1. One `idma_reg64_1d` APB register frontend and one DMA stream.
2. A request FIFO of depth 3.
3. A 32-bit transfer-ID generator.
4. An `idma_backend_rw_axi` backend.
5. An `axi_rw_join` that combines the backend's separate read and write paths.

There is no midend in this wrapper. The DUT is the APB slave and AXI master. The testbench supplies the APB master and AXI slave/memory service.

### 1.2 Clock, reset, and widths

| Item | RTL baseline |
| --- | --- |
| Clock | `clk_i`, shared by wrapper and testbench interfaces |
| Reset | `rst_ni`, active low; generated frontend uses asynchronous assertion |
| APB register data | 32 bits |
| APB register decode | 9-bit address path inside generated register block |
| DMA / AXI address | 64 bits (`AddrWidth = 64`) |
| AXI data | 32 bits (4 bytes per beat) |
| AXI ID | 1 bit |
| AXI user | 1 bit |
| Transfer length | 32 bits in the wrapper request type; upper programmed length word is zero |

The wrapper is parameterized by APB and AXI request/response types. The testbench typedefs must match these widths. The external APB address typedef width has not been fixed by the wrapper itself; only its low 9 bits are consumed by the generated register block.

Other relevant wrapper parameters are `NumAxInFlight = 3`, `BufferDepth = 3`, `RequestFifoDepth = 3`, `BurstLen = 8`, `HardwareLegalizer = 1`, `RejectZeroTransfers = 1`, and `ErrorCap = idma_pkg::NO_ERROR_HANDLING`.

### 1.3 Register map and transfer control

Offsets are byte addresses. Stream 0 is the only stream in this baseline.

| Register | Offset | Access | Meaning |
| --- | ---: | --- | --- |
| `conf` | `0x000` | Read/write | Backend options |
| `status[0]` | `0x004` | Read | Busy status |
| `next_id[0]` | `0x044` | Read | Returns next transfer ID and launches the configured transfer |
| `done_id[0]` | `0x084` | Read | Most recently completed transfer ID |
| `dst_addr[0]` | `0x0D0` | Read/write | Destination address bits 31:0 |
| `dst_addr[1]` | `0x0D4` | Read/write | Destination address bits 63:32 |
| `src_addr[0]` | `0x0D8` | Read/write | Source address bits 31:0 |
| `src_addr[1]` | `0x0DC` | Read/write | Source address bits 63:32 |
| `length[0]` | `0x0E0` | Read/write | Length bits 31:0 |
| `length[1]` | `0x0E4` | Read/write | Length bits 63:32; write zero in this baseline |

The frontend captures source, destination, and length when the read side-effect for `next_id[0]` occurs. It holds the resulting request until accepted by the request path. The APB sequence/driver must therefore issue exactly one launch read per transfer, not retry it as an ordinary idempotent read.

The transfer ID is 32 bits. The wrapper retires backend responses unconditionally (`backend_rsp_ready = 1`). The frontend receives the completed ID and busy state; the wrapper includes queued FIFO work in the busy indication.

### 1.4 AXI and transfer behavior

- The backend generates AXI INCR traffic and the hardware legalizer is enabled for burst splitting and data realignment.
- The baseline data width is 32 bits. AXI burst length is limited by AXI4 and the 4 KiB boundary; backend `BurstLen` is configured as 8.
- The backend is configured for up to 3 in-flight AX transactions and buffer depth 3. Exact channel-level scheduling is owned by the backend RTL.
- Zero-length transfers are rejected by the backend. The RTL generates an error completion with backend error type; the intended software-visible behavior and test pass criterion still need to be agreed.
- AXI error handling is configured as `NO_ERROR_HANDLING`. Software-visible DMA recovery from AXI error responses is outside this baseline contract.
- Reset resets DUT state. It cannot undo AXI writes already accepted by the memory service.

## 2. Shared verification configuration

### 2.1 Transfer configuration

The shared transfer configuration represents the values programmed for one 1D transfer. The following members follow directly from the selected RTL. Additional policy fields remain open.

| Member | Width / meaning | Status |
| --- | --- | --- |
| `src_addr` | 64-bit byte address | Confirmed |
| `dst_addr` | 64-bit byte address | Confirmed |
| `length_bytes` | 32-bit byte count | Confirmed for baseline |
| `transfer_id` | 32-bit ID returned by launch read | Assigned at launch |
| Backend option fields | Values represented by `conf` register | Component/test owner chooses unless another component consumes them |

Initial tests should constrain the upper 32 bits of the hardware's 64-bit length register to zero. The selected scope is a byte-copy transfer with compute disabled.

### 2.2 Interface declarations

The interfaces will use the same clock and reset as the DUT. Signal-level interface definitions should preserve the PULP APB/AXI typedef field meanings.

APB request fields from the vendored APB typedef are `paddr`, `pprot`, `psel`, `penable`, `pwrite`, `pwdata`, and `pstrb`; response fields are `pready`, `prdata`, and `pslverr`.

AXI request/response channel fields should follow the vendored `axi/typedef.svh` definitions and the AXI4 protocol. The concrete interface modports, clocking blocks, and external APB address width are not prescribed by the wrapper.

*The interface owner chooses concrete declarations, modports/clocking blocks, APB address typedef width, and sampling mechanics. Record the resulting signal-level shape and timing assumptions here because the DUT top and agents share them.*

### 2.3 Register abstraction layer boundary

The RAL register block models the 32-bit APB registers and byte offsets in Section 1.3, including the low/high words for the 64-bit source address, destination address, and length. Its APB adapter uses the public APB agent transaction API. The environment should update the RAL mirror from observed APB monitor transactions using one prediction mechanism.

Reading `next_id[0]` launches a transfer. Any RAL frontdoor read of that register must be issued exactly once for the transfer; mirror/check operations must not trigger an additional read. Confirm RAL access rights and reset values against the generated register RTL before implementing the model.

## 3. Observed transaction contracts

Monitors publish observed bus activity, not sequence intent. Transaction objects must be safe to publish through UVM analysis ports (including a clear ownership/copy policy).

### 3.1 APB transaction

Minimum information needed by consumers: byte address, read/write direction, write data, write strobes, read data, slave error, and the completed APB handshake. Wait duration may be included for timing coverage.

*The APB agent owner chooses the transaction class and internal representation. Agree with scoreboard/coverage owners on the observed information they need, then record only the shared analysis-port type and its externally consumed fields here.*

### 3.2 AXI transaction

The monitor must distinguish read-address, read-data, write-address, write-data, and write-response handshakes. The scoreboard and coverage will need address, ID, burst metadata, beat data, write strobes, response status, and observed timing/backpressure information. The exact transaction granularity (one object per channel handshake, per beat, or assembled burst) is not selected here.

*The AXI agent owner chooses transaction granularity and internal representation. Agree with scoreboard/coverage owners on the observed information they need, then record the shared analysis-port type and required externally consumed fields here.*

## 4. Memory model contract

The AXI service memory is byte-addressed, services DUT AXI reads and writes, and applies each write beat's byte strobes. Its supported address window is a testbench choice within the 64-bit AXI address space. Out-of-range behavior must be explicit and deterministic.

The service memory is not the sole golden reference. The expected-memory/reference state must be separately maintained so that an error in AXI service behavior cannot silently become the expected result.

The memory-model owner is responsible for its internal storage representation and private helper API. They should choose and document initialization and AXI access behavior, address window, uninitialized-byte behavior, and out-of-range policy in the component documentation or code comments. Only calls or semantics used by other components need to be copied into this shared contract.

## 5. Reference model and scoreboard handoff

The reference model predicts a byte-for-byte 1D copy from the transfer configuration and initial source bytes. It must not derive expected destination contents from DUT outputs or from the AXI service memory after the DUT has modified it. It should support byte lengths and address alignment independently of AXI burst implementation details.

The scoreboard consumes observed APB and AXI activity plus expected results. It checks programmed configuration, observed memory traffic/data, destination result, completion ID, and missing/unexpected activity. Coverage consumes observed monitor transactions independently of scoreboard pass/fail decisions.

The reference-model owner is responsible for the model algorithm, source snapshot mechanism, and internal API. They should propose the expected-result handoff to the scoreboard; the reference-model and scoreboard owners agree on that boundary and record its externally visible fields and timing here. Keep model internals in the reference-model documentation/code comments.

## 6. Behavioral policies to finalize

### 6.1 Completion polling

RTL facts: the launch read returns the next transfer ID; `done_id[0]` reflects the completed ID from the transfer-ID generator; `status[0]` reports busy information, including queued work.

The sequence/test owner chooses polling interval and timeout. Since the ID and completion registers are part of the shared DUT behavior, agree on the completion criterion with the environment/scoreboard owners and record it here. For multiple outstanding requests, define how each launched ID is recognized as complete.

### 6.2 Zero-length transfer

RTL fact: the backend rejects zero length and emits an error completion. AXI traffic should not be needed for that request.

The test owner defines the pass criterion for the zero-length negative test, using the RTL behavior above. Record any APB-visible behavior relied upon by other components here; do not require agreement on test-specific reporting details.

### 6.3 Reset during activity

RTL fact: DUT state resets asynchronously active-low; already completed memory writes persist in the memory model.

The reset-test owner proposes the reset scenario. The AXI memory-model, reference-model, and scoreboard owners agree only on cross-component expectations such as persistence of already accepted writes and treatment of incomplete expected transfers; record those shared semantics here. Internal reset cleanup remains each component owner's choice.

## 7. Shared package and ownership boundary

The shared package should own common constants and types used by multiple components: register offsets, transfer configuration, and agreed APB/AXI analysis transaction types. The interfaces own signal connectivity and protocol-level clocking conventions. The memory model and reference model should consume public APIs defined here rather than private implementation details.

The package/interface owners choose file and package organization. Keep shared declarations limited to common constants, configuration fields, and transaction/handoff types actually consumed across component boundaries. Owners retain responsibility for private helper types and implementation details.

## 8. Acceptance check

The shared contract is sufficiently defined for a component to proceed when:

- APB/AXI interface declarations and widths are fixed.
- Transfer configuration and observed transaction fields are fixed.
- Any memory-model calls or behaviors used outside that component are fixed; private storage/API choices remain with its owner.
- The reference-model-to-scoreboard handoff is agreed; model algorithm and internal APIs remain with the reference-model owner.
- Launch, completion, zero-length, and reset policies are documented.
- Each component owner can implement their component without needing to change another owner's private implementation.
