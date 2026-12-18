#!/usr/bin/env bash
# Fast full-network check with Verilator (>= 5.0): ~1.5 s per beat.
# Usage (from the repository root):  bash rtl/fcsnn_posit/run_verilator.sh [hardware/fcsnn_posit8]
set -e
RTL="$(cd "$(dirname "$0")" && pwd)"
DATA="${1:-hardware/fcsnn_posit8}"
cd "$DATA"
verilator --binary --timing -O2 -Wno-fatal -Wno-lint -Wno-style -I. -I"$RTL" \
    --top-module tb_fcsnn_posit8_accel "$RTL/tb_fcsnn_posit8_accel.v" "$RTL/fcsnn_posit8_accel.v" -Mdir obj_vl > verilator_build.log
./obj_vl/Vtb_fcsnn_posit8_accel > sim_accel_verilator.log
grep -E "MISMATCH|RTL vs|Average|PASS|FAIL" sim_accel_verilator.log
