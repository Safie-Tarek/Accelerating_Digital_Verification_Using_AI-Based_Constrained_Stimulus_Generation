// uvm_tb/agents/axi_agent/axi_agent_config.sv
//
// Shared definitions + configuration object of the AXI slave agent.
// This file must be the FIRST one included by the agent (items/driver/monitor use its types).
// Widths follow the idma_wrapper baseline (see doc/verification/Shared Interfaces and Contracts.md).

`ifndef AXI_AGENT_CONFIG_SV
`define AXI_AGENT_CONFIG_SV

// ---------------------------------------------------------------------------
// Fixed DUT widths. If the shared package (idma_uvm_pkg) later defines them,
// delete these and use the shared ones.
// ---------------------------------------------------------------------------
parameter int unsigned AXI_ADDR_W   = 64;
parameter int unsigned AXI_DATA_W   = 32;
parameter int unsigned AXI_ID_W     = 1;
parameter int unsigned AXI_USER_W   = 1;
parameter int unsigned AXI_STRB_W   = AXI_DATA_W / 8;
parameter int unsigned AXI_BUS_BYTES = AXI_DATA_W / 8;

typedef bit [AXI_ADDR_W-1:0] axi_addr_t;
typedef bit [AXI_DATA_W-1:0] axi_data_t;
typedef bit [AXI_STRB_W-1:0] axi_strb_t;
typedef bit [AXI_ID_W-1:0]   axi_id_t;
typedef bit [AXI_USER_W-1:0] axi_user_t;

typedef enum bit [1:0] {
  AXI_BURST_FIXED = 2'b00,
  AXI_BURST_INCR  = 2'b01,
  AXI_BURST_WRAP  = 2'b10
} axi_burst_e;

typedef enum bit [1:0] {
  AXI_RESP_OKAY   = 2'b00,
  AXI_RESP_EXOKAY = 2'b01,
  AXI_RESP_SLVERR = 2'b10,
  AXI_RESP_DECERR = 2'b11
} axi_resp_e;

// How the slave drives AWREADY / WREADY / ARREADY
typedef enum {
  AXI_READY_ALWAYS,      // ready stays high
  AXI_READY_RANDOM,      // each cycle: high with probability ready_prob %
  AXI_READY_DELAYED,     // after valid is seen, wait random delay, then raise ready
  AXI_READY_BURST_STALL  // ready high for N cycles, then low for M cycles
} axi_ready_mode_e;

// Forward declaration: the class is owned by the memory-model teammate
// (uvm_tb/memory_model/idma_memory_model.sv). Remove if compiled before this file.
typedef class idma_memory_model;

class axi_agent_config extends uvm_object;
  `uvm_object_utils(axi_agent_config)

  // ---- 1) Basic setup ----------------------------------------------------
  virtual axi_if            vif;
  uvm_active_passive_enum   is_active     = UVM_ACTIVE;  // PASSIVE = monitor only
  bit                       checks_enable = 1;           // protocol checks inside the monitor

  // ---- 2) Memory model (owned by teammate) -------------------------------
  idma_memory_model         mem;

  // ---- 3) Response latency, in clock cycles ------------------------------
  int unsigned r_first_lat_min = 0;   // AR handshake -> first RVALID
  int unsigned r_first_lat_max = 3;
  int unsigned r_beat_lat_min  = 0;   // gap between R beats (0 = back-to-back)
  int unsigned r_beat_lat_max  = 0;
  int unsigned b_lat_min       = 0;   // last W handshake -> BVALID
  int unsigned b_lat_max       = 3;

  // ---- 4) Ready back-pressure, per channel -------------------------------
  axi_ready_mode_e aw_ready_mode = AXI_READY_RANDOM;
  axi_ready_mode_e w_ready_mode  = AXI_READY_RANDOM;
  axi_ready_mode_e ar_ready_mode = AXI_READY_RANDOM;

  int unsigned ready_prob    = 70;    // 0..100, for AXI_READY_RANDOM
  int unsigned ready_dly_min = 0;     // for AXI_READY_DELAYED
  int unsigned ready_dly_max = 4;
  int unsigned stall_on_min  = 1;     // for AXI_READY_BURST_STALL
  int unsigned stall_on_max  = 4;
  int unsigned stall_off_min = 1;
  int unsigned stall_off_max = 8;

  // ---- 5) Outstanding limits (DUT uses NumAxInFlight = 3) ----------------
  int unsigned max_outstanding_rd = 4;
  int unsigned max_outstanding_wr = 4;

  // ---- 6) Optional response injection (off by default) -------------------
  bit          err_inject_en = 0;
  int unsigned err_pct       = 0;                 // % of transactions that fail
  axi_resp_e   err_resp_type = AXI_RESP_SLVERR;

  function new(string name = "axi_agent_config");
    super.new(name);
  endfunction

  // ---- Helpers -----------------------------------------------------------

  // Random value in [lo, hi]; tolerant if lo > hi
  static function int unsigned rnd(int unsigned lo, int unsigned hi);
    return (hi <= lo) ? lo : $urandom_range(hi, lo);
  endfunction

  function int unsigned get_r_first_lat(); return rnd(r_first_lat_min, r_first_lat_max); endfunction
  function int unsigned get_r_beat_lat();  return rnd(r_beat_lat_min,  r_beat_lat_max);  endfunction
  function int unsigned get_b_lat();       return rnd(b_lat_min,       b_lat_max);       endfunction

  // Response code for one transaction (called by the slave sequence)
  function axi_resp_e pick_resp();
    if (err_inject_en && ($urandom_range(99, 0) < err_pct))
      return err_resp_type;
    return AXI_RESP_OKAY;
  endfunction

  // Call from the agent's build_phase
  function void validate();
    if (vif == null)
      `uvm_fatal("AXI_CFG", "vif is not set")
    if (ready_prob > 100 || err_pct > 100)
      `uvm_fatal("AXI_CFG", "ready_prob / err_pct must be in 0..100")
    if (r_first_lat_min > r_first_lat_max || r_beat_lat_min > r_beat_lat_max ||
        b_lat_min > b_lat_max || ready_dly_min > ready_dly_max)
      `uvm_warning("AXI_CFG", "A latency min is larger than its max; max will be used")
    if (is_active == UVM_ACTIVE && mem == null)
      `uvm_warning("AXI_CFG", "Active slave but no memory model handle")
  endfunction

  function string convert2string();
    return $sformatf("AXI agent cfg: %s ready_prob=%0d%% r_first=[%0d:%0d] r_beat=[%0d:%0d] b_lat=[%0d:%0d] err_inject=%0b",
                     is_active.name(), ready_prob,
                     r_first_lat_min, r_first_lat_max, r_beat_lat_min, r_beat_lat_max,
                     b_lat_min, b_lat_max, err_inject_en);
  endfunction

endclass

`endif
