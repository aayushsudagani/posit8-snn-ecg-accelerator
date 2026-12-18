<div align="center">

# Posit-8 SNN Accelerator for ECG Arrhythmia Detection

**A Verilog spiking neural network accelerator that classifies heartbeats with 8-bit posit arithmetic, verified bit-exact against its trained PyTorch model.**

[![CI](https://github.com/aayushsudagani/posit8-snn-ecg-accelerator/actions/workflows/ci.yml/badge.svg)](https://github.com/aayushsudagani/posit8-snn-ecg-accelerator/actions/workflows/ci.yml)
![Verilog](https://img.shields.io/badge/RTL-Verilog-1f6feb)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white)
![Simulators](https://img.shields.io/badge/Sim-Icarus%20%7C%20Verilator-2ea44f)
![Arithmetic](https://img.shields.io/badge/Arithmetic-posit(8%2C0)-8250df)
![Dataset](https://img.shields.io/badge/Dataset-MIT--BIH-b35900)

</div>

## Table of Contents

- [Overview & Motivation](#overview--motivation)
- [Demo](#demo)
- [Architecture / How It Works](#architecture--how-it-works)
- [Key Features](#key-features)
- [Results](#results)
- [Getting Started](#getting-started)
- [Repository Structure](#repository-structure)
- [Limitations & Roadmap](#limitations--roadmap)
- [Dataset & Author](#dataset--author)

## Overview & Motivation

Wearable ECG monitors need to spot abnormal heartbeats on a tight memory and energy budget. Storing a network's weights in 32-bit floating point is expensive on a small FPGA or ASIC, and moving to 8 bits often raises two questions: does accuracy survive, and does the hardware still compute what the trained model computed?

This project answers both for a spiking neural network (SNN):

- **Accuracy:** 8-bit posit weights and membrane potentials match the FP32 macro-F1 with **4x less weight memory** (105 KB instead of 420 KB).
- **Correctness:** an integer-only reference model links PyTorch to the RTL. It agrees with PyTorch on all 49,691 test beats, and the RTL matches it on all 339 beats simulated.

## Demo

<!-- Replace docs/demo-placeholder.svg with your recording, e.g. docs/demo.gif -->
<p align="center">
  <img src="docs/demo-placeholder.svg" alt="Demo placeholder: RTL simulation and waveform recording" width="750">
</p>
<p align="center"><em>Placeholder: RTL simulation classifying real ECG beats.</em></p>

## Architecture / How It Works

```mermaid
flowchart TD
    A["ECG recording"] --> B["Band-pass"]
    B --> C["Beat window"]
    B --> D["RR features"]
    C --> E["290 inputs"]
    D --> E
    E --> F["Rate encoder"]
    F --> G["256 LIF"]
    G --> H["128 LIF"]
    H --> I["5 LIF"]
    I --> J["Argmax"]
    J --> K["Beat class"]
    classDef rtl fill:#1f6feb,stroke:#1f6feb,color:#ffffff
    class F,G,H,I,J rtl
```

- **Preprocessing (Python):** a 0.5 to 40 Hz band-pass filter, then a 250-sample window per beat plus 40 bits of RR-interval features, giving 290 8-bit inputs.
- **Accelerator (Verilog, blue blocks):** an integer rate encoder and three layers of leaky integrate-and-fire (LIF) neurons run for 25 timesteps. The output neuron that spikes most sets the class: N, S, V, F or Q.

Each neuron update runs in four steps:

1. **Decode** each posit-8 weight to fixed point.
2. **Accumulate** the weights of active inputs in a 26-bit quire, with no intermediate rounding.
3. **Integrate and leak:** `v = round(round(v + I) * 0.9)`, rounding to the nearest posit-8 value.
4. **Fire and reset:** emit a spike and reset to 0 when `v >= 1.0`.

The same trained model is checked at every level:

```mermaid
flowchart LR
    P["PyTorch model"] --> Q["Integer model"] --> R["Verilog RTL"]
```

- **PyTorch to integer model (`hw_model.py`):** identical on all 49,691 test beats.
- **Integer model to RTL:** bit-exact on all 339 beats simulated.

The arithmetic rules are documented in [`rtl/fcsnn_posit/README.md`](rtl/fcsnn_posit/README.md).

## Key Features

- **Verifies RTL bit-exactly:** spike counts and predicted class match the golden model on 39 selected and 300 random MIT-BIH test beats.
- **Cuts weight memory by 4x:** 107,648 weights take 105.1 KB in posit-8, against 420.5 KB in FP32.
- **Accumulates without rounding error:** an exact quire holds each synaptic sum until the neuron update.
- **Compares six number formats:** FP32, BF16, Fix16 and posit(8, es = 0, 1, 2), all trained and tested the same way.
- **Evaluates without patient leakage:** training, validation and test sets use different patients, and the test set plays no part in model selection.

## Results

Results are on the MIT-BIH DS2 test set (49,691 beats from 22 patients not seen in training). Se is sensitivity and +P is positive predictivity.

| Format | Weight memory | Macro-F1 (N, S, V, F) | V Se / +P | S Se / +P | Accuracy |
| :--- | ---: | ---: | :---: | :---: | ---: |
| FP32 | 420.5 KB | 0.488 | 88.0% / 71.2% | 28.2% / 19.1% | 85.09% |
| BF16 | 210.2 KB | 0.489 | 87.9% / 71.4% | 28.3% / 19.3% | 85.13% |
| Fix16 | 210.2 KB | 0.489 | 88.0% / 71.2% | 28.0% / 19.1% | 85.10% |
| **Posit(8,0), in hardware** | **105.1 KB** | **0.490** | **88.6% / 71.7%** | **30.5% / 19.9%** | **83.76%** |
| Posit(8,1) | 105.1 KB | 0.494 | 88.5% / 72.1% | 28.9% / 19.9% | 85.88% |
| Posit(8,2) | 105.1 KB | 0.488 | 87.1% / 72.0% | 26.9% / 19.1% | 86.12% |

About 89% of the test beats are normal, so always predicting "normal" scores 89.03% accuracy while detecting no arrhythmia. Macro-F1 and per-class sensitivity are the fairer measures here. The macro-F1 differences between formats are small enough to treat as a tie.

**Hardware:** 2,727,943 cycles per beat in simulation, or 27.3 ms at a 100 MHz clock. The design processes one synapse per clock.

<p align="center">
  <img src="results_final/confusion_matrix_posit8_es0.png" alt="Confusion matrix of the posit(8,0) model on the DS2 test set" width="520">
</p>

## Getting Started

### Prerequisites

- Python 3.12 (the version used in CI)
- [Icarus Verilog](https://github.com/steveicarus/iverilog), and Verilator 5.0 or later for fast full-network runs
- Optional: Xilinx Vivado for synthesis

On Ubuntu 24.04:

```bash
sudo apt-get update
sudo apt-get install -y git python3-venv iverilog verilator
```

### Installation

```bash
git clone https://github.com/aayushsudagani/posit8-snn-ecg-accelerator.git
cd posit8-snn-ecg-accelerator
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Run the tests and RTL simulation

The trained weights and golden test beats are included, so none of this needs the dataset.

```bash
# Software unit tests
python -m pytest -q test_modules.py test_stdp.py phase2_smote_rmlp/test_phase2.py

# Posit-8 unit tests, plus 3 beats through the full accelerator (Icarus Verilog)
BEATS=3 bash rtl/fcsnn_posit/run_sim.sh

# All 39 golden beats (Verilator)
bash rtl/fcsnn_posit/run_verilator.sh
```

The Verilator run should end with:

```text
RTL vs golden: 39 / 39 beats bit-exact (0 mismatches)
RTL vs true label: 16 / 39 correct
Average cycles per beat: 2727943
PASS
```

The golden set deliberately takes about 8 beats from every class, including the rare ones the model handles poorly. That is why its label score is far below the full test-set accuracy.

### Reproduce the accuracy results

Download the ZIP of the [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/) from PhysioNet and save it in the repository root as `mit-bih-arrhythmia-database-1.0.0.zip`. Then run:

```bash
python data_loader.py --rr
python evaluate.py --models-dir models_final --out-dir results/reproduced
```

### Train and export your own model

```bash
python train.py --mode fp32 --rr --epochs 25 --patience 6 --lr 3e-4 \
    --weight-decay 1e-3 --input-dropout 0.1 --save-dir models/custom
python train.py --mode posit8_es0 --rr --epochs 10 --patience 4 --lr 1e-4 \
    --weight-decay 1e-3 --input-dropout 0.1 \
    --init-from models/custom/snn_fp32.pt --save-dir models/custom
python export_hardware.py --ckpt models/custom/snn_posit8_es0.pt
```

The export step overwrites the weights and golden files in `hardware/fcsnn_posit8/`.

## Repository Structure

```text
.
├── rtl/fcsnn_posit/         Accelerator, testbenches, simulation and synthesis scripts
├── hardware/fcsnn_posit8/   Exported weights, golden vectors, simulation logs, model card
├── models_final/            Trained checkpoints for the six number formats
├── results_final/           Test-set metrics and plots
├── results_stdp_*/          STDP learning experiments
├── phase2_smote_rmlp/       Recurrent SNN with SMOTE (software only)
├── data_loader.py           MIT-BIH preprocessing and patient-level split
├── quantization.py          Posit-8, BF16 and Fix16 quantizers
├── fc_snn.py                SNN model (neurons in lif_neuron.py)
├── train.py, evaluate.py    Training and evaluation
├── hw_model.py              Bit-exact integer reference model
└── export_hardware.py       Exports weights and test vectors for the RTL
```

## Limitations & Roadmap

This is a research prototype and **not a medical device**.

- **Weak classes:** the model catches most ventricular (V) beats but misses about 70% of supraventricular (S) beats and 94% of fusion (F) beats.
- **No FPGA numbers yet:** a Vivado script for the Artix-7 is included but has not been run, so LUT, BRAM, timing and power results are still to come.
- **RR features come from the host:** the accelerator does not compute them on-chip.

Planned next:

- [ ] Run Vivado synthesis and publish resource, timing and power reports
- [ ] Process several neurons in parallel to cut latency
- [ ] Compute RR intervals in hardware
- [ ] Move the recurrent model to RTL: in software it reaches [0.511 macro-F1 and 91.93% accuracy](phase2_smote_rmlp/results/phase2_benchmark_report.md) with posit(8,0), though it detects fewer V beats

## Dataset & Author

ECG data comes from the MIT-BIH Arrhythmia Database on PhysioNet. If you use this work, please also cite:

- Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. *IEEE Engineering in Medicine and Biology Magazine* 20(3):45-50, 2001.
- Goldberger AL, et al. PhysioBank, PhysioToolkit, and PhysioNet. *Circulation* 101(23):e215-e220, 2000.

Built by **Sudagani Sai Ayush**, B.Tech ECE, IIIT Manipur. [GitHub](https://github.com/aayushsudagani) | [LinkedIn](https://www.linkedin.com/in/aayush-sudagani-a1251b368)
