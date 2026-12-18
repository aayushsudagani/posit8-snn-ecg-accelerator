# Hardware results — posit8 FC-SNN accelerator (fill from Vivado)

Design: `rtl/fcsnn_posit/fcsnn_posit8_accel.v`, posit(8, es=0), 290-256-128-5, T = 25,
one synapse per clock. Run `vivado -mode batch -source rtl/fcsnn_posit/synth_fcsnn_posit8.tcl`
from the repository root; the reports land in `hardware/fcsnn_posit8/vivado/`.

| Metric | Value | Source |
| --- | --- | --- |
| Weight memory | 105.1 KB (107,648 posit8 bytes) | parameter count |
| Cycles per beat | 2,727,943 | RTL simulation |
| Latency per beat @ 100 MHz | 27.3 ms | cycles / clock |
| BRAM tiles | TBD | `utilization_impl.rpt` |
| LUTs | TBD | `utilization_impl.rpt` |
| Flip-flops | TBD | `utilization_impl.rpt` |
| DSP slices | TBD | `utilization_impl.rpt` |
| Fmax / WNS at 100 MHz | TBD | `timing.rpt` |
| Dynamic power | TBD | `power.rpt` |
| Energy per beat | TBD | power x latency |
