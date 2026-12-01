# PULP iDMA — Dependency & Constraint Map

What you need is a **dependency/constraint map**, not just a register dictionary.

The important distinction is:

- Some values are **fixed by the wrapper parameters**.
- Some register values are **limited by those parameters**.
- Some register fields are **dependent on each other**.
- Some values are **not numerically restricted by the spec**, but their meaning depends on another field.
- Some relationships are only **expected behavior and must be verified in the generated RTL**.

---

## 1. The big picture

For your design, think of the dependencies like this:

```text
                WRAPPER PARAMETERS
                       │
          ┌────────────┼────────────┐
          ▼            ▼            ▼
      AddrWidth     DataWidth    TFLenWidth
        = 64          = 32          = 32
          │            │            │
          ▼            ▼            ▼
     src_addr       AXI data      length
     dst_addr       4 bytes       32-bit
          │
          │
          └──────────────┐
                         ▼
                 DMA TRANSFER
                         │
              ┌──────────┴──────────┐
              ▼                     ▼
        AXI READ                  AXI WRITE
        from src                  to dst
              │                     │
              └──────────┬──────────┘
                         ▼
                 length bytes
```

And the control side is:

```text
conf
 │
 ├── protocol configuration
 │
 └── decouple_aw
          │
          ▼
     R-AW coupling
     available because
     RAWCouplingAvail = 1


src_addr + dst_addr + length
              │
              ▼
          next_id READ
              │
              ▼
        Transfer ID assigned
              │
              ▼
         AXI transfer
              │
              ▼
         done_id updated
```

---

## 2. First: fixed values that control everything

These are **not software registers**. They are parameters in `idma_wrapper.sv`.

| Parameter | Value | Restricts / determines |
|---|---:|---|
| `DataWidth` | 32 | AXI data width |
| `AddrWidth` | 64 | `src_addr` and `dst_addr` width |
| `AxiIdWidth` | 1 | AXI ID width |
| `UserWidth` | 1 | AXI USER width |
| `NumAxInFlight` | 3 | Maximum backend AXI concurrency configuration |
| `BufferDepth` | 3 | Backend data-buffer depth |
| `TFLenWidth` | 32 | Transfer-length field width |
| `BurstLen` | 8 | Backend burst configuration |
| `RequestFifoDepth` | 3 | Number of queued frontend requests |
| `MemSysDepth` | 0 | No additional memory-system pipeline |
| `CombinedShifter` | 0 | Separate read/write alignment shifters |
| `EnableCompute` | 0 | No compute/data transformation |
| `RAWCouplingAvail` | 1 | R-AW coupling hardware exists |
| `HardwareLegalizer` | 1 | Hardware legalizes AXI bursts |
| `RejectZeroTransfers` | 1 | Zero-length requests are rejected |
| `ErrorCap` | `NO_ERROR_HANDLING` | Interactive error handling disabled |

### Important dependency

Because:

```text
DataWidth = 32
```

then:

```text
StrbWidth = DataWidth / 8
          = 32 / 8
          = 4
```

So the AXI write strobe is effectively:

```text
WSTRB[3:0]
```

There are **4 byte lanes**.

That means one AXI data beat carries:

```text
4 bytes
```

but this **does NOT mean every DMA transfer must have a length that is a multiple of 4**.

For example:

```text
length = 1
length = 3
length = 5
length = 17
```

can still be meaningful because the backend has alignment/byte-lane handling.

---

## 3. `AddrWidth` → `src_addr` and `dst_addr`

The wrapper has:

```text
AddrWidth = 64
```

Therefore:

```text
src_addr : 64 bits
dst_addr : 64 bits
```

The two are independent.

For example:

```text
src_addr = 0x0000000000001000
dst_addr = 0x0000000000008000
```

is valid conceptually.

There is **no requirement in the spec that**:

```text
src_addr < dst_addr
```

or:

```text
src_addr != dst_addr
```

The addresses can even be equal or overlap unless your verification environment chooses to exclude such cases.

---

## 4. `length` → controlled by `TFLenWidth`

The wrapper has:

```text
TFLenWidth = 32
```

Therefore the transfer length field is 32 bits.

The important distinction is:

```text
length = number of BYTES to transfer
```

not:

```text
number of AXI beats
```

So:

```text
length = 16
```

means:

```text
copy 16 bytes
```

not 16 AXI transactions.

### Register representation

The guide specifies:

```text
length[0] = lower 32 bits
length[1] = upper 32 bits
```

For the baseline configuration:

```text
length[1] = 0
```

So a normal transfer is represented as:

```text
length = {length[1], length[0]}
```

and because the baseline only supports the lower 32-bit length:

```text
length[1] = 0
```

Example:

```text
length = 100
```

becomes:

```text
length[0] = 100
length[1] = 0
```

---

## 5. `src_addr` register pair

The source address is split into two 32-bit registers:

```text
src_addr[0] → lower 32 bits
src_addr[1] → upper 32 bits
```

Therefore:

```text
src_addr = {src_addr[1], src_addr[0]}
```

For example:

```text
src_addr = 0x0000000012345678
```

becomes:

```text
src_addr[1] = 0x00000000
src_addr[0] = 0x12345678
```

Another example:

```text
src_addr = 0xABCDEF0012345678
```

becomes:

```text
src_addr[1] = 0xABCDEF00
src_addr[0] = 0x12345678
```

### Dependency

```text
AddrWidth = 64
       ↓
src_addr = 64 bits
       ↓
src_addr[0] + src_addr[1]
       ↓
complete 64-bit source address
```

---

## 6. `dst_addr` register pair

Exactly the same relationship applies:

```text
dst_addr = {dst_addr[1], dst_addr[0]}
```

where:

```text
dst_addr[0] → lower 32 bits
dst_addr[1] → upper 32 bits
```

So:

```text
dst_addr[1] = 0x00000000
dst_addr[0] = 0x00002000
```

means:

```text
dst_addr = 0x0000000000002000
```

---

## 7. The three most important registers depend on each other

These are:

```text
src_addr
dst_addr
length
```

Together they define the actual DMA operation.

You can think of them as:

```text
           src_addr
              │
              │ read
              ▼
        ┌─────────────┐
        │             │
        │    DMA      │
length  │   transfer  │
───────►│             │
        │             │
        └─────────────┘
              │
              │ write
              ▼
           dst_addr
```

The reference model therefore computes:

```text
for i = 0 to length-1:

    memory[dst_addr + i]
        =
    memory[src_addr + i]
```

So these three values are directly dependent.

### Example

```text
src_addr = 0x1000
dst_addr = 0x2000
length   = 5
```

means:

```text
0x1000 → 0x2000
0x1001 → 0x2001
0x1002 → 0x2002
0x1003 → 0x2003
0x1004 → 0x2004
```

---

## 8. Address + length creates the transfer range

This is one of the most important things to understand for verification.

The source range is:

```text
[src_addr, src_addr + length - 1]
```

The destination range is:

```text
[dst_addr, dst_addr + length - 1]
```

For:

```text
src_addr = 0x1000
dst_addr = 0x2000
length   = 16
```

you get:

```text
Source:
0x1000 → 0x100F

Destination:
0x2000 → 0x200F
```

Therefore:

```text
last_source_address      = src_addr + length - 1
last_destination_address = dst_addr + length - 1
```

This relationship is extremely useful when checking AXI traffic.

---

## 9. `length` does NOT directly determine AXI burst length

This is an important distinction.

You have:

```text
length = DMA transfer size
```

and:

```text
BurstLen = backend AXI burst configuration
```

They are **not the same variable**.

For example:

```text
BurstLen = 8
length   = 100
```

does **not** mean the DMA performs exactly 8 bytes.

The hardware legalizer can split the requested transfer into legal AXI bursts.

So:

```text
DMA length
      ↓
legalizer
      ↓
multiple AXI bursts
```

The resulting AXI bursts also have to respect things such as AXI burst limits and page boundaries.

---

## 10. `DataWidth` affects AXI `ARSIZE` / `AWSIZE`

You have:

```text
DataWidth = 32 bits
```

which gives:

```text
32 / 8 = 4 bytes per full data beat
```

Therefore the natural full-width AXI beat size is:

```text
4 bytes
```

This affects the AXI `SIZE` field.

The important distinction is:

```text
length
```

controls **how many bytes the DMA wants to move**,

while:

```text
DataWidth
```

controls **how much data the AXI interface can carry per full-width beat**.

So:

```text
DataWidth = 32
```

does not force:

```text
length = multiple of 4
```

---

## 11. `WSTRB` depends on the actual byte usage

Because:

```text
DataWidth = 32
```

you have:

```text
WSTRB[3:0]
```

Each bit corresponds to one byte lane:

```text
WSTRB[0] → byte 0
WSTRB[1] → byte 1
WSTRB[2] → byte 2
WSTRB[3] → byte 3
```

For example:

```text
WDATA = ABCD1234
WSTRB = 1111
```

means all four bytes are written.

But:

```text
WSTRB = 0011
```

means only the corresponding enabled byte lanes are written.

This is why the verification memory model must apply `WSTRB` instead of blindly writing the entire `WDATA`.

---

## 12. `src_addr` alignment and `dst_addr` alignment are related to AXI behavior

The specification explicitly says the source and destination may be unaligned.

For example:

```text
src_addr = 0x1001
dst_addr = 0x2003
length   = 5
```

is conceptually:

```text
Source                  Destination

0x1001 ──────────────► 0x2003
0x1002 ──────────────► 0x2004
0x1003 ──────────────► 0x2005
0x1004 ──────────────► 0x2006
0x1005 ──────────────► 0x2007
```

The backend's alignment logic and byte-lane buffering handle the difference.

So do **not** create a verification rule such as:

```text
src_addr % 4 == 0
```

or:

```text
dst_addr % 4 == 0
```

unless your actual RTL imposes that restriction.

The study guide specifically says unaligned transfers are part of the baseline behavior.

---

## 13. `conf` is different

`conf` does **not** contain:

```text
src_addr
dst_addr
length
```

Those are separate configuration registers.

Instead, `conf` contains transfer options/configuration.

The important option identified in the specification is:

```text
decouple_aw
```

So conceptually:

```text
src_addr ──────┐
dst_addr ──────┤
length ────────┤
               ├──► DMA request
conf ──────────┘
```

---

## 14. `decouple_aw` has a hardware dependency

This is an excellent example of a register value being constrained by a parameter.

You have:

```text
RAWCouplingAvail = 1
```

Therefore the hardware supports the R-AW coupling mechanism.

Then:

```text
decouple_aw
```

controls whether a transfer opts into that behavior.

So:

```text
RAWCouplingAvail = 0
```

would mean the hardware mechanism isn't available.

But your wrapper has:

```text
RAWCouplingAvail = 1
```

so the option can be used.

Conceptually:

```text
RAWCouplingAvail
       │
       ▼
Hardware supports coupling
       │
       ▼
decouple_aw
       │
       ├── 0 → don't enable that option
       │
       └── 1 → opt into coupling
```

The exact field encoding should still be taken from the generated register definition.

---

## 15. `EnableCompute = 0` restricts what the transfer can do

Your wrapper has:

```text
EnableCompute = 0
```

Therefore the backend has **no compute stage**.

So your baseline transfer is:

```text
source bytes
     ↓
read
     ↓
alignment/buffer
     ↓
write
     ↓
destination bytes
```

not:

```text
source
 ↓
compute
 ↓
modified data
 ↓
destination
```

Therefore the fundamental functional expectation is:

```text
destination[i] = source[i]
```

for every transferred byte.

---

## 16. `RejectZeroTransfers = 1` directly restricts `length`

This is one of the clearest register-value dependencies.

Your wrapper has:

```text
RejectZeroTransfers = 1
```

Therefore:

```text
length = 0
```

is a rejected transfer.

The specification says the expected behavior is:

```text
error completion
+
no AXI memory transaction
```

So:

```text
length = 0
       │
       ▼
RejectZeroTransfers = 1
       │
       ▼
reject
       │
       ├── error completion
       └── no AXI memory traffic
```

This gives you an excellent negative test.

---

## 17. `length[1]` has a baseline restriction

The guide explicitly says:

```text
length[1] = 0
```

for the baseline.

Therefore:

```text
length[1] ≠ 0
```

should **not** be treated as an ordinary baseline transfer.

This is different from saying the hardware physically cannot represent a nonzero upper word. The important point is:

> The project baseline defines the upper length word as zero.

So your verification environment should normally generate:

```text
length[1] = 0
```

and put the actual byte count in:

```text
length[0]
```

---

## 18. `next_id` is not an ordinary register

This is probably the most important register behavior to remember.

Normally you think:

```text
read register → get value
```

But:

```text
next_id
```

has a **read side effect**.

Reading:

```text
next_id[0]
```

does this:

```text
APB read
   ↓
frontend samples:
    src_addr
    dst_addr
    length
    conf
   ↓
launch transfer
   ↓
generate transfer ID
   ↓
return ID
```

Therefore:

```text
next_id READ
```

is effectively the **launch command**.

---

## 19. `next_id` therefore depends on the configuration registers

The relationship is:

```text
src_addr
dst_addr
length
conf
   │
   │ configured BEFORE
   ▼
read next_id
   │
   ▼
snapshot configuration
   │
   ▼
create idma_req_t
   │
   ▼
transfer_id
```

Therefore you should not think:

```text
next_id = independent value
```

Think:

```text
next_id READ = "launch using the configuration currently programmed"
```

---

## 20. Why reading `next_id` twice is dangerous

Suppose you do:

```text
write src_addr
write dst_addr
write length

read next_id
read next_id
```

That can mean:

```text
Transfer #1 launched
Transfer #2 launched
```

not:

```text
one transfer + reading the ID twice
```

Therefore:

```text
1 intended transfer
        ↓
exactly 1 completed next_id read
```

This is a critical verification rule.

---

## 21. `transfer_id` depends on `next_id`

The transfer ID is generated when the request is launched.

So:

```text
next_id read
     ↓
ID generated
     ↓
returned to software/testbench
```

The ID is then used to identify completion.

So:

```text
transfer_id
      │
      ├── launch identification
      │
      └── completion identification
```

---

## 22. `done_id` depends on completed backend responses

The completion path is:

```text
frontend request
      ↓
request FIFO
      ↓
backend
      ↓
AXI transfer
      ↓
backend response
      ↓
backend_rsp_valid
      +
backend_rsp_ready
      ↓
transfer ID retired
      ↓
completed_id
      ↓
done_id
```

The wrapper has:

```text
backend_rsp_ready = 1
```

so when:

```text
backend_rsp_valid = 1
```

the response is accepted.

The important handshake is:

```text
backend_rsp_valid && backend_rsp_ready
```

---

## 23. `done_id` is therefore related to `next_id`

You can think of:

```text
next_id
```

as:

> Which ID did I get when I launched?

while:

```text
done_id
```

means:

> Which ID has most recently completed?

Therefore:

```text
launch:
    next_id → ID = N

completion:
    done_id → eventually becomes N
```

For a single transfer:

```text
read next_id
→ receive 7

wait

read done_id
→ eventually receive 7
```

That indicates completion.

---

## 24. `status[0]` depends on backend/FIFO activity

The wrapper defines busy feedback using:

```text
buffer_busy =
    backend_busy.buffer_busy
    |
    fifo_req_valid
```

So the important relationship is:

```text
backend busy
      OR
request waiting in FIFO
      ↓
frontend reports busy
```

Therefore a request can make the frontend busy even when the backend itself has not started processing it yet.

This is important:

```text
FIFO contains request
       ↓
backend may appear not busy
       ↓
frontend can still be BUSY
```

because:

```text
fifo_req_valid = 1
```

---

## 25. `RequestFifoDepth = 3` restricts queued requests

The wrapper has:

```text
RequestFifoDepth = 3
```

Therefore the frontend/backend FIFO can hold up to three requests according to the configured FIFO depth.

This does **not** mean:

```text
only 3 transfers can ever exist
```

It means the FIFO has depth 3.

So distinguish:

```text
RequestFifoDepth = 3
```

from:

```text
NumAxInFlight = 3
```

They are **not the same thing**.

---

## 26. `NumAxInFlight = 3` vs `RequestFifoDepth = 3`

These two numbers happen to both be 3, but they control different things.

### `RequestFifoDepth`

Controls:

```text
frontend → backend request queue
```

### `NumAxInFlight`

Controls:

```text
backend AXI transaction concurrency
```

So:

```text
RequestFifoDepth
      ↓
how many DMA requests can queue


NumAxInFlight
      ↓
how much AXI transaction concurrency the backend is configured for
```

Do **not** assume that changing one automatically changes the other.

---

## 27. `BurstLen` vs `length`

Again, these look related but are different.

```text
length
```

means:

> Total number of bytes requested by the DMA transfer.

while:

```text
BurstLen
```

is:

> Backend burst-length configuration.

Therefore:

```text
length   = 100 bytes
BurstLen = 8
```

does not mean:

```text
8-byte transfer
```

The legalizer determines how the 100-byte request is represented as legal AXI bursts.

---

## 28. `HardwareLegalizer = 1` creates another dependency

Because:

```text
HardwareLegalizer = 1
```

the backend can transform:

```text
one large DMA request
```

into:

```text
multiple legal AXI bursts
```

So your verification must distinguish:

```text
1 DMA request
```

from:

```text
N AXI bursts
```

and from:

```text
M AXI beats
```

They are three different levels.

```text
DMA request
     ↓
legalizer
     ↓
AXI burst 0
AXI burst 1
AXI burst 2
...
     ↓
AXI beats
```

---

## 29. 4 KiB boundaries can affect AXI burst splitting

The specification explicitly says the legalizer must respect AXI page boundaries.

So even if:

```text
BurstLen
```

would allow a large burst, the actual AXI burst may need to be split when the transfer crosses a page boundary.

For example, conceptually:

```text
DMA request
0x0FF0 → length 32
```

crosses:

```text
0x1000
```

So the legalizer may produce multiple AXI bursts rather than one burst spanning the boundary.

This gives you a useful dependency:

```text
src_addr
   +
length
   ↓
does transfer cross 4 KiB boundary?
   ↓
yes → legalizer may split burst
```

---

## 30. `src_addr`, `dst_addr`, and `length` determine alignment cases

These three values also determine whether the transfer is:

```text
aligned
```

or:

```text
unaligned
```

For example:

```text
src_addr = 0x1000
dst_addr = 0x2000
```

both are aligned to 4-byte data width.

But:

```text
src_addr = 0x1001
dst_addr = 0x2003
```

are unaligned.

Because:

```text
DataWidth = 32 bits
           = 4 bytes
```

you can classify alignment using the lower two address bits.

Conceptually:

```text
address % 4 == 0 → 4-byte aligned
address % 4 != 0 → unaligned
```

The project explicitly expects unaligned transfers to be considered.

---

## 31. `CombinedShifter = 0`

This parameter controls the alignment hardware configuration.

You have:

```text
CombinedShifter = 0
```

meaning the design uses separate read/write alignment shifters rather than a combined shifter.

Therefore, when studying alignment:

```text
source-side alignment
```

and:

```text
destination-side alignment
```

should be thought about separately.

Do not interpret this as a register restriction on `src_addr` or `dst_addr`.

---

## 32. `EnableCompute = 0` + `length` + addresses

These three establish the baseline functional equation:

```text
for i = 0 ... length-1:

    destination[dst_addr + i]
        =
    source[src_addr + i]
```

So if:

```text
src_addr = 0x1000
dst_addr = 0x3000
length   = 4
```

and memory contains:

```text
0x1000 = AA
0x1001 = BB
0x1002 = CC
0x1003 = DD
```

then expected:

```text
0x3000 = AA
0x3001 = BB
0x3002 = CC
0x3003 = DD
```

---

## 33. The most important dependency table

Use this as your quick-reference sheet.

| Value | Depends on | Restriction / relationship |
|---|---|---|
| `src_addr` | `AddrWidth` | 64-bit address |
| `dst_addr` | `AddrWidth` | 64-bit address |
| `length[0]` | `TFLenWidth` | Lower 32 bits of length |
| `length[1]` | baseline configuration | Must be 0 in baseline |
| `length` | `src_addr`, `dst_addr` | Defines source/destination ranges |
| `StrbWidth` | `DataWidth` | `32/8 = 4` |
| AXI data beat | `DataWidth` | 4 bytes/full-width beat |
| AXI alignment | `DataWidth` | 4-byte natural alignment |
| `decouple_aw` | `RAWCouplingAvail` | Coupling hardware must be available |
| zero `length` | `RejectZeroTransfers` | Rejected when parameter = 1 |
| compute behavior | `EnableCompute` | No transformation when = 0 |
| AXI burst splitting | `HardwareLegalizer` | Legalization enabled when = 1 |
| queued requests | `RequestFifoDepth` | FIFO depth = 3 |
| AXI concurrency | `NumAxInFlight` | Configured concurrency = 3 |
| `next_id` | `src_addr`, `dst_addr`, `length`, `conf` | Reading launches using current config |
| `transfer_id` | `next_id` launch | ID assigned to launched transfer |
| `done_id` | backend completion | Tracks most recently completed ID |
| `status[0]` | backend + FIFO | Busy when backend/FIFO has work |
| AXI burst count | `length`, addresses, `BurstLen`, boundaries | Determined by backend/legalizer |
| `WSTRB` | AXI data width + byte alignment/data usage | 4 byte lanes |
| AXI traffic | `length` | Zero-length rejection means no AXI traffic expected |
| expected destination | `src_addr`, `dst_addr`, `length` | Byte-for-byte copy |

---

## 34. The dependency chain you should memorize

For your project, this is probably the single most useful mental model:

```text
                  FIXED RTL PARAMETERS
                         │
       ┌─────────────────┼─────────────────┐
       │                 │                 │
       ▼                 ▼                 ▼
   AddrWidth          DataWidth        TFLenWidth
      64                 32                32
       │                  │                 │
       ▼                  ▼                 ▼
 src/dst addresses    4-byte beat       32-bit length
       │                  │                 │
       └────────────┐     │     ┌───────────┘
                    ▼     ▼     ▼
                 DMA REQUEST
                    │
          ┌─────────┼─────────┐
          │         │         │
          ▼         ▼         ▼
      src_addr   dst_addr   length
          │         │         │
          └─────────┼─────────┘
                    ▼
              read next_id
                    │
                    ▼
              transfer_id
                    │
                    ▼
              request FIFO
                    │
                    ▼
              AXI backend
                    │
          ┌─────────┴─────────┐
          ▼                   ▼
       AXI READ            AXI WRITE
          │                   │
          └─────────┬─────────┘
                    ▼
              AXI completion
                    │
                    ▼
                 done_id
```

And parallel to that:

```text
conf
 │
 └── decouple_aw
        │
        ▼
   R-AW coupling


RejectZeroTransfers = 1
        │
        ▼
length = 0
        │
        ▼
reject + error completion
        │
        └── no AXI memory transaction


EnableCompute = 0
        │
        ▼
byte-for-byte copy


HardwareLegalizer = 1
        │
        ▼
DMA request → legal AXI bursts
```

The key is that **`src_addr`, `dst_addr`, and `length` are the actual transfer definition; `conf` modifies how the backend handles that transfer; `next_id` launches it; and `done_id` tells you which transfer has completed.**

---

*Source: `RTL Design Project Specs.md`*