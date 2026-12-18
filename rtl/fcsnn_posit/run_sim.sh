#!/usr/bin/env bash
# Simulate the posit8 FC-SNN accelerator against the golden reference.
# Usage (from the repository root):  bash rtl/fcsnn_posit/run_sim.sh [hardware/fcsnn_posit8]
# Icarus needs ~45 s per beat for the full network; set BEATS=3 for a quick check,
# or use run_verilator.sh (~1.5 s per beat).
set -e
RTL="$(cd "$(dirname "$0")" && pwd)"
DATA="${1:-hardware/fcsnn_posit8}"
cd "$DATA"
ES=$(grep "localparam ES" params.vh | sed 's/[^0-9]//g')
echo "== posit8 unit tests (es=0,1,2) =="
for e in 0 1 2; do
  iverilog -g2012 -DES_VAL=$e -I "$RTL" -o tb_units_$e "$RTL/tb_posit8_units.v"
  vvp -n tb_units_$e | grep -E "PASS|FAIL|MISMATCH"
done
echo "== full accelerator vs golden (es=$ES) =="
iverilog -g2012 -I . -I "$RTL" -o tb_accel "$RTL/tb_fcsnn_posit8_accel.v" "$RTL/fcsnn_posit8_accel.v"
vvp -n tb_accel ${BEATS:+"+beats=$BEATS"} > sim_accel.log
grep -E "MISMATCH|RTL vs|Average|PASS|FAIL" sim_accel.log
