# Phase 2 Benchmark: Spiking rMLP + SMOTE + sparsity (AAMI DS2 test set)

Model selection: patient-level validation split of DS1 (macro-F1 over N,S,V,F). DS2 evaluated once.

| Number System | Bits | Weight Mem (KB) | Acc (%) | Always-N Acc (%) | Macro-F1 (NSVF) | S Se/+P (%) | V Se/+P (%) | F Se/+P (%) | Spike Rate (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| FP32 | 32 | 740.5 | 91.36 | 89.03 | 0.5108 | 34.7 / 54.2 | 71.8 / 61.8 | 0.0 / 0.0 | 5.77 |
| POSIT8_ES1 | 8 | 185.1 | 91.46 | 89.03 | 0.5123 | 36.9 / 52.4 | 70.2 / 61.5 | 0.3 / 1.0 | 6.12 |
| POSIT8_ES2 | 8 | 185.1 | 91.21 | 89.03 | 0.5126 | 36.9 / 52.8 | 70.2 / 61.9 | 0.3 / 0.4 | 6.13 |
| POSIT8_ES0 | 8 | 185.1 | 91.93 | 89.03 | 0.5106 | 32.4 / 50.7 | 70.9 / 66.8 | 0.0 / 0.0 | 6.05 |
| FIX16 | 16 | 370.2 | 91.20 | 89.03 | 0.5078 | 34.7 / 52.5 | 71.5 / 61.0 | 0.0 / 0.0 | 5.77 |
| BF16 | 16 | 370.2 | 91.18 | 89.03 | 0.5064 | 33.5 / 51.4 | 71.0 / 62.0 | 0.3 / 0.4 | 5.72 |

## Quantization error (FP32 weights, post-training quantization)

| Number System | Membrane MSE vs FP32 | Prediction agreement (%) |
| :--- | :---: | :---: |
| POSIT8_ES1 | 3.841e-01 | 99.6 |
| POSIT8_ES2 | 5.034e-01 | 99.6 |
| POSIT8_ES0 | 4.209e-01 | 99.6 |
| FIX16 | 6.110e-01 | 99.6 |
| BF16 | 9.612e-02 | 99.2 |
