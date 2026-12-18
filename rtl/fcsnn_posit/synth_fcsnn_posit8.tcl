# Vivado non-project synthesis + implementation of the posit8 FC-SNN accelerator.
# NOTE: not yet run in Vivado - check the first run's log.
# Usage (from the repository root):  vivado -mode batch -source rtl/fcsnn_posit/synth_fcsnn_posit8.tcl
# Weight .hex files are read from hardware/fcsnn_posit8 (written by export_hardware.py).
set part  xc7a100tcsg324-1
set rtl   [file normalize rtl/fcsnn_posit]
set data  [file normalize hardware/fcsnn_posit8]
set out   [file normalize hardware/fcsnn_posit8/vivado]
file mkdir $out

# ES and BETA must match params.vh
set fp [open $data/params.vh r]; set params [read $fp]; close $fp
regexp {localparam ES = (\d+);} $params -> ES
regexp {BETA = 8'h([0-9A-Fa-f]+);} $params -> BETA_HEX

read_verilog -sv $rtl/fcsnn_posit8_accel.v
set_property include_dirs [list $rtl] [current_fileset]
# $readmemh uses relative names (w1_posit8.hex ...), so run synthesis from the data folder
cd $data
synth_design -top fcsnn_posit8_accel -part $part -include_dirs $rtl \
    -generic ES=$ES -generic BETA=8'h$BETA_HEX

create_clock -name clk -period 10.000 [get_ports clk]
report_utilization -file $out/utilization_synth.rpt
opt_design; place_design; route_design
report_utilization -file $out/utilization_impl.rpt
report_timing_summary -file $out/timing.rpt
# Vectorless power estimate; for a real number run report_power with a SAIF from simulation
set_switching_activity -default_toggle_rate 12.5
report_power -file $out/power.rpt
puts "Reports written to $out — copy LUT/FF/BRAM/DSP/power/Fmax into hardware_resource_comparison.md"
