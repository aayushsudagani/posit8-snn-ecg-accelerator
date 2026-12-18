# Posit-8 FC-SNN accelerator (bit-exact with the trained model)

Synthesizable Verilog for the final design. It reproduces the trained network exactly:
`hw_model.py` is the integer reference, and the testbench compares the RTL against it.

## Files

| File | What it is |
| --- | --- |
| `posit8_pkg.vh` | Posit(8, es) decode and rounding functions (es = 0, 1, 2) |
| `fcsnn_posit8_accel.v` | The accelerator: integer rate encoder → 290-256-128-5 LIF network → spike counts + argmax |
| `tb_posit8_units.v` | Checks decoding of all 256 codes and ~2,700 rounding cases per scale, including every exact tie |
| `tb_fcsnn_posit8_accel.v` | Runs real DS2 test beats and compares spike counts and class with `golden.txt` |
| `run_sim.sh` / `run_sim.bat` | Run both testbenches with Icarus Verilog |
| `synth_fcsnn_posit8.tcl` | Vivado batch synthesis + implementation (Artix-7 xc7a100t) |

`export_hardware.py` writes the weights, parameters and golden files to
`hardware/fcsnn_posit8/`.

## Arithmetic contract (same as `hw_model.py`)

- **Number format:** every posit8 value is an integer multiple of 2^-F, where
  F = 6·2^es (es = 1 gives F = 12). Values are decoded to signed fixed-point integers.
- **Encoder:** u = 8-bit input code; `acc += 4u`; spike if `acc ≥ 255·T`, then
  `acc -= 255·T`.
- **Synaptic current:** the exact sum of the weights of the active inputs, held in a
  wide accumulator (a quire, 2F + 14 bits). It is never rounded until the LIF step.
- **LIF:**
  - `v_int = round(v + I)`
  - `v_decay = round(v_int · β)`, with β = posit(0.9) and an exact product
  - `spike = v_decay ≥ 1.0` (posit bytes compare like signed integers)
  - `v_next = spike ? 0 : v_decay`
- **Rounding:** to the nearest posit value; an exact tie goes to the lower value;
  saturates at ±maxpos. This equals `torch.bucketize` in `quantization.py`. The encoder
  is a 7-step binary search over the monotonic posit codes, so it needs no lookup table.
- **Layer timing:** layer l+1 uses layer l's spikes from the same timestep. The output is
  spike counts over T = 25 steps, and argmax picks the lowest index on ties.

## Timing

The design processes one synapse per clock. Synapse reads use a 1-cycle BRAM
latency, and the LIF update takes 2 clocks per neuron. One beat takes about 2.73 M
cycles, which is about 27 ms at 100 MHz; a heartbeat lasts about 800 ms. Throughput
can be raised later by processing several neurons in parallel (one weight BRAM per
lane).

## RR features

The network has 290 inputs: 250 ECG samples plus 40 thermometer bits for the four RR
features. In this version the host computes the RR features and sends them as 0/255
codes, exactly as `data_loader.py` does. A small R-peak interval counter can move this
into hardware later.

## How to run

```bash
python export_hardware.py --ckpt <final posit8 checkpoint>   # once per frozen model
bash rtl/fcsnn_posit/run_sim.sh                              # unit tests + accelerator vs golden
vivado -mode batch -source rtl/fcsnn_posit/synth_fcsnn_posit8.tcl
```
