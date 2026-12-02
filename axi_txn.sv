// uvm_tb/agents/axi_agent/axi_txn.sv
//
// One COMPLETE observed AXI burst (read or write), assembled by the monitor.
// Published on read_ap / write_ap. Consumers: scoreboard, coverage, slave sequence.
//
// Ownership/copy policy: the monitor publishes a clone() of its working object,
// so subscribers may keep the handle and nobody else modifies it.

`ifndef AXI_TXN_SV
`define AXI_TXN_SV

class axi_txn extends uvm_sequence_item;
  `uvm_object_utils(axi_txn)

  // ---- Address-channel fields (what the DUT asked for) -------------------
  rand bit          is_write;
  rand axi_id_t     id;
  rand axi_addr_t   addr;      // byte address of the first beat (may be unaligned)
  rand bit [7:0]    len;       // beats - 1
  rand bit [2:0]    size;      // bytes per beat = 2**size
  rand axi_burst_e  burst;
       bit          lock;
       bit [3:0]    cache;
       bit [2:0]    prot;
       bit [3:0]    qos;
       bit [3:0]    region;
       axi_user_t   user;

  // ---- Data / response (what actually happened on the bus) ---------------
  axi_data_t        data[$];   // one entry per beat (W data for writes, R data for reads)
  axi_strb_t        strb[$];   // writes only: one entry per beat
  axi_resp_e        rresp[$];  // reads only: one entry per beat
  axi_resp_e        bresp = AXI_RESP_OKAY;   // writes only

  // ---- Timing / back-pressure observed (for coverage) --------------------
  time              t_addr_hs;       // time of the address handshake
  time              t_end;           // time of last beat (RLAST) or B handshake
  int unsigned      addr_wait;       // cycles AxVALID was high before AxREADY
  int unsigned      beat_wait[$];    // per beat: cycles VALID was high before READY
                                     //   (WVALID->WREADY for writes, RVALID->RREADY for reads)
  int unsigned      resp_lat;        // read : AR handshake -> first RVALID (cycles)
                                     // write: last W handshake -> BVALID (cycles)

  // ---- Legality constraints (only matter if someone randomizes the item) -
  constraint c_size   { size <= $clog2(AXI_BUS_BYTES); }
  constraint c_burst  { burst inside {AXI_BURST_FIXED, AXI_BURST_INCR, AXI_BURST_WRAP}; }
  constraint c_wrap   { (burst == AXI_BURST_WRAP)  -> len inside {1, 3, 7, 15}; }
  constraint c_fixed  { (burst == AXI_BURST_FIXED) -> len <= 15; }

  function new(string name = "axi_txn");
    super.new(name);
  endfunction

  // ---- Geometry helpers --------------------------------------------------
  function int unsigned num_beats();       return len + 1;      endfunction
  function int unsigned bytes_per_beat();  return 1 << size;    endfunction

  // Byte address of beat n (0-based), following the AXI address equations.
  // Beat 0 keeps the (possibly unaligned) start address.
  function axi_addr_t beat_addr(int unsigned n);
    int unsigned nb      = bytes_per_beat();
    int unsigned total   = nb * (len + 1);
    axi_addr_t   aligned = (addr / nb) * nb;
    axi_addr_t   lower;
    axi_addr_t   a;
    if (n == 0 || burst == AXI_BURST_FIXED) return addr;
    a = aligned + n * nb;
    if (burst == AXI_BURST_WRAP) begin
      lower = (addr / total) * total;
      if (a >= lower + total) a = a - total;
    end
    return a;
  endfunction

  // Address of the bus-wide word that beat n belongs to
  // (wstrb bit i  <->  byte at beat_bus_addr(n) + i).
  function axi_addr_t beat_bus_addr(int unsigned n);
    return beat_addr(n) & ~axi_addr_t'(AXI_BUS_BYTES - 1);
  endfunction

  // INCR bursts must not cross a 4 KiB boundary
  function bit crosses_4k();
    return (burst == AXI_BURST_INCR) && ((addr >> 12) != (beat_addr(len) >> 12));
  endfunction

  // ---- UVM plumbing ------------------------------------------------------
  virtual function void do_copy(uvm_object rhs);
    axi_txn r;
    super.do_copy(rhs);
    if (!$cast(r, rhs)) `uvm_fatal("AXI_TXN", "do_copy: type mismatch")
    is_write = r.is_write;  id = r.id;      addr = r.addr;
    len = r.len;            size = r.size;  burst = r.burst;
    lock = r.lock;          cache = r.cache; prot = r.prot;
    qos = r.qos;            region = r.region; user = r.user;
    data = r.data;          strb = r.strb;  rresp = r.rresp;  bresp = r.bresp;
    t_addr_hs = r.t_addr_hs; t_end = r.t_end;
    addr_wait = r.addr_wait; beat_wait = r.beat_wait; resp_lat = r.resp_lat;
  endfunction

  // Compares protocol content only; timing fields are ignored on purpose
  virtual function bit do_compare(uvm_object rhs, uvm_comparer comparer);
    axi_txn r;
    if (!$cast(r, rhs)) return 0;
    return super.do_compare(rhs, comparer) &&
           is_write == r.is_write && id == r.id && addr == r.addr &&
           len == r.len && size == r.size && burst == r.burst &&
           data == r.data && strb == r.strb &&
           rresp == r.rresp && bresp == r.bresp;
  endfunction

  virtual function string convert2string();
    string s = $sformatf("%s id=%0d addr=0x%0h len=%0d size=%0d burst=%s",
                         is_write ? "WR" : "RD", id, addr, len, size, burst.name());
    foreach (data[i])
      s = {s, $sformatf("\n  beat%0d: addr=0x%0h data=0x%0h%s", i, beat_addr(i), data[i],
                        (is_write && i < strb.size()) ? $sformatf(" strb=%b", strb[i]) : "")};
    if (is_write) s = {s, $sformatf("\n  bresp=%s", bresp.name())};
    return s;
  endfunction

endclass

`endif
