# Run Questa from the repository root:
#   vlib work
#   vlog -sv -work work -f sim/compile.f
#
# This file compiles the bundled iDMA RTL and project wrapper. UVM sources are
# scaffolded under uv_tb/ and are not yet included; legacy PULP testbenches are
# under rtl/testbench/ and are not part of this wrapper file list.

+incdir+rtl/include
+incdir+rtl/vendor/pulp/common_cells/include
+incdir+rtl/vendor/pulp/axi/include
+incdir+rtl/vendor/pulp/apb/include
+incdir+rtl/vendor/pulp/axi_stream/include
+incdir+rtl/vendor/pulp/obi/include

rtl/vendor/pulp/common_cells/src/cc_pkg.sv
rtl/vendor/pulp/axi/src/axi_pkg.sv
rtl/vendor/pulp/apb/src/apb_pkg.sv
rtl/vendor/pulp/obi/src/obi_pkg.sv
rtl/idma_pkg.sv
rtl/generated/idma_generated.sv
rtl/vendor/pulp/common_cells/src/cc_stream_fifo_optimal_wrap.sv
rtl/vendor/pulp/axi/src/axi_rw_join.sv
rtl/frontend/idma_transfer_id_gen.sv
rtl/backend/idma_axi_read.sv
rtl/backend/idma_axi_write.sv
rtl/backend/idma_channel_coupler.sv
rtl/backend/idma_dataflow_element.sv
rtl/backend/idma_error_handler.sv
rtl/backend/idma_legalizer_page_splitter.sv
rtl/backend/idma_legalizer_pow2_splitter.sv
rtl/idma_wrapper.sv
