// uvm_tb/agents/axi_agent/axi_seq_item.sv
//
// Slave RESPONSE item: what the slave sequence hands to the driver for ONE observed request.
//   read  request -> rdata[] / rresp[] per beat + latencies
//   write request -> bresp + latency before BVALID
//
// Ready back-pressure is NOT here on purpose: READY must be driven before the request
// is known, so it is controlled by axi_agent_config (which tests may change at run time).

`ifndef AXI_SEQ_ITEM_SV
`define AXI_SEQ_ITEM_SV

class axi_slave_rsp_item extends uvm_sequence_item;
  `uvm_object_utils(axi_slave_rsp_item)

  bit               is_write;
  axi_id_t          id;          // echoed on RID / BID

  // ---- Read response -----------------------------------------------------
  axi_data_t        rdata[$];    // one per beat
  axi_resp_e        rresp[$];    // one per beat
  int unsigned      first_lat;   // cycles from AR handshake to first RVALID
  int unsigned      beat_gap[$]; // idle cycles BEFORE each beat after the first (size = beats-1)

  // ---- Write response ----------------------------------------------------
  axi_resp_e        bresp = AXI_RESP_OKAY;
  int unsigned      b_lat;       // cycles from last W handshake to BVALID

  function new(string name = "axi_slave_rsp_item");
    super.new(name);
  endfunction

  // Fill latencies for a read of n beats from the config knobs
  function void set_read_timing(axi_agent_config cfg, int unsigned n);
    first_lat = cfg.get_r_first_lat();
    beat_gap.delete();
    for (int i = 1; i < n; i++) beat_gap.push_back(cfg.get_r_beat_lat());
  endfunction

  // Fill latency for a write response from the config knobs
  function void set_write_timing(axi_agent_config cfg);
    b_lat = cfg.get_b_lat();
  endfunction

  virtual function void do_copy(uvm_object rhs);
    axi_slave_rsp_item r;
    super.do_copy(rhs);
    if (!$cast(r, rhs)) `uvm_fatal("AXI_RSP", "do_copy: type mismatch")
    is_write = r.is_write;  id = r.id;
    rdata = r.rdata;        rresp = r.rresp;
    first_lat = r.first_lat; beat_gap = r.beat_gap;
    bresp = r.bresp;        b_lat = r.b_lat;
  endfunction

  virtual function string convert2string();
    if (is_write)
      return $sformatf("RSP WR id=%0d bresp=%s b_lat=%0d", id, bresp.name(), b_lat);
    return $sformatf("RSP RD id=%0d beats=%0d first_lat=%0d", id, rdata.size(), first_lat);
  endfunction

endclass

`endif
