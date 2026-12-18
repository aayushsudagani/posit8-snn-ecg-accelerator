# Benchmark Summary: ECG SNN across number systems (AAMI DS2 test set)

Model selection used a patient-level validation split of DS1; DS2 was evaluated once.

| Number System | Bits | Weight Mem (KB) | Acc (%) | Always-N Acc (%) | Macro-F1 (NSVF) | S Se/+P (%) | V Se/+P (%) | F Se/+P (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| FP32 | 32 | 420.5 | 85.09 | 89.03 | 0.4885 | 28.2 / 19.1 | 88.0 / 71.2 | 5.7 / 0.7 |
| BF16 | 16 | 210.2 | 85.13 | 89.03 | 0.4886 | 28.3 / 19.3 | 87.9 / 71.4 | 4.6 / 0.5 |
| FIX16 | 16 | 210.2 | 85.10 | 89.03 | 0.4886 | 28.0 / 19.1 | 88.0 / 71.2 | 6.4 / 0.8 |
| POSIT8_ES0 | 8 | 105.1 | 83.76 | 89.03 | 0.4904 | 30.5 / 19.9 | 88.6 / 71.7 | 5.7 / 0.6 |
| POSIT8_ES1 | 8 | 105.1 | 85.88 | 89.03 | 0.4938 | 28.9 / 19.9 | 88.5 / 72.1 | 5.7 / 0.7 |
| POSIT8_ES2 | 8 | 105.1 | 86.12 | 89.03 | 0.4885 | 26.9 / 19.1 | 87.1 / 72.0 | 3.6 / 0.5 |

## Quantization error (FP32 weights, post-training quantization)

| Number System | Membrane MSE vs FP32 | Prediction agreement with FP32 (%) |
| :--- | :---: | :---: |
| BF16 | 8.851e-03 | 100.0 |
| FIX16 | 1.532e+00 | 100.0 |
| POSIT8_ES0 | 2.185e-01 | 100.0 |
| POSIT8_ES1 | 2.070e-01 | 100.0 |
| POSIT8_ES2 | 1.238e-01 | 100.0 |

Notes: weight memory is computed from the parameter count; FPGA LUT/FF/DSP/power numbers must come from the Vivado utilization and power reports.
