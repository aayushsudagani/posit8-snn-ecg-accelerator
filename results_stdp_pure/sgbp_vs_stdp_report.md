# SGBP vs. STDP on AAMI DS2 (test set)

Both selected on a patient-level validation split of DS1 (macro-F1), DS2 evaluated once.

| Number System | STDP init | SGBP Macro-F1 | STDP Macro-F1 | STDP Acc (%) | Always-N Acc (%) | STDP S Se (%) | STDP V Se (%) | STDP F Se (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| FP32 | random | 0.4885 | 0.2552 | 88.68 | 89.03 | 0.0 | 4.7 | 0.0 |
| FIX16 | random | 0.4886 | 0.2526 | 88.73 | 89.03 | 0.0 | 3.9 | 0.0 |
| POSIT8_ES0 | random | 0.4904 | 0.2355 | 89.03 | 89.03 | 0.0 | 0.0 | 0.0 |

A warm-started model is 'SGBP + STDP fine-tuning'; only randomly initialised runs measure STDP learning.
