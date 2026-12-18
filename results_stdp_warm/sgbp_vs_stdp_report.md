# SGBP vs. STDP on AAMI DS2 (test set)

Both selected on a patient-level validation split of DS1 (macro-F1), DS2 evaluated once.

| Number System | STDP init | SGBP Macro-F1 | STDP Macro-F1 | STDP Acc (%) | Always-N Acc (%) | STDP S Se (%) | STDP V Se (%) | STDP F Se (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| FP32 | SGBP warm start | 0.4885 | 0.4334 | 78.22 | 89.03 | 21.0 | 92.9 | 9.3 |
| BF16 | SGBP warm start | 0.4886 | 0.4344 | 78.82 | 89.03 | 20.5 | 92.5 | 9.8 |
| FIX16 | SGBP warm start | 0.4886 | 0.4328 | 78.21 | 89.03 | 21.1 | 92.7 | 9.3 |
| POSIT8_ES0 | SGBP warm start | 0.4904 | 0.4367 | 78.27 | 89.03 | 20.9 | 92.2 | 10.6 |
| POSIT8_ES1 | SGBP warm start | 0.4938 | 0.4330 | 78.00 | 89.03 | 21.8 | 91.6 | 8.5 |
| POSIT8_ES2 | SGBP warm start | 0.4885 | 0.4526 | 83.11 | 89.03 | 20.9 | 91.6 | 8.8 |

A warm-started model is 'SGBP + STDP fine-tuning'; only randomly initialised runs measure STDP learning.
