"""
metrics.py — AAMI EC57-style evaluation metrics for ECG beat classification
===========================================================================
Overall accuracy is misleading on MIT-BIH: ~89% of DS2 beats are Normal, so a
model that always predicts "N" already scores ~89%. Report instead:
  - Sensitivity (Se, recall) and Positive Predictivity (+P, precision) per class
  - F1 per class and macro-F1 over the clinically relevant classes N, S, V, F
    (class Q has only 8 train / 7 test beats in the inter-patient split, so it
     is reported but excluded from the macro average)
  - The majority-class baseline, so every number has a reference point
"""

import numpy as np
from sklearn.metrics import confusion_matrix

CLASS_NAMES = ['N', 'S', 'V', 'F', 'Q']
MAIN_CLASSES = [0, 1, 2, 3]  # N, S, V, F


def aami_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(5)))
    per_class = {}
    for c, name in enumerate(CLASS_NAMES):
        tp = cm[c, c]
        fn = cm[c, :].sum() - tp
        fp = cm[:, c].sum() - tp
        se = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = 2 * se * ppv / (se + ppv) if (se + ppv) > 0 else 0.0
        per_class[name] = {'Se': float(se), '+P': float(ppv), 'F1': float(f1), 'support': int(cm[c, :].sum())}

    acc = float(np.trace(cm) / max(cm.sum(), 1))
    majority = float(np.bincount(y_true, minlength=5).max() / max(len(y_true), 1))
    macro_f1 = float(np.mean([per_class[CLASS_NAMES[c]]['F1'] for c in MAIN_CLASSES]))
    macro_se = float(np.mean([per_class[CLASS_NAMES[c]]['Se'] for c in MAIN_CLASSES]))
    return {
        'accuracy': acc,
        'majority_baseline': majority,
        'macro_f1': macro_f1,          # over N, S, V, F
        'macro_se': macro_se,          # balanced accuracy over N, S, V, F
        'per_class': per_class,
        'confusion_matrix': cm,
    }


def format_metrics(m: dict, title: str = '') -> str:
    lines = []
    if title:
        lines.append(title)
    lines.append(f"  Accuracy {m['accuracy']*100:6.2f}%  (always-'N' baseline: {m['majority_baseline']*100:.2f}%)"
                 f" | Macro-F1(NSVF) {m['macro_f1']:.4f} | Balanced Se(NSVF) {m['macro_se']*100:.2f}%")
    lines.append("  Class |   Se (%) |   +P (%) |     F1 | support")
    for name in CLASS_NAMES:
        p = m['per_class'][name]
        lines.append(f"  {name:>5} | {p['Se']*100:8.2f} | {p['+P']*100:8.2f} | {p['F1']:.4f} | {p['support']:7d}")
    if m['accuracy'] <= m['majority_baseline']:
        lines.append("  NOTE: accuracy is not above the always-'N' baseline — look at Se/+P of S, V, F.")
    return "\n".join(lines)


def metrics_to_row(m: dict, prefix: str = '') -> dict:
    """Flat dict for CSV export."""
    row = {
        f'{prefix}Accuracy (%)': m['accuracy'] * 100,
        f'{prefix}Majority Baseline (%)': m['majority_baseline'] * 100,
        f'{prefix}Macro F1 (NSVF)': m['macro_f1'],
        f'{prefix}Balanced Se (NSVF) (%)': m['macro_se'] * 100,
    }
    for name in CLASS_NAMES:
        p = m['per_class'][name]
        row[f'{prefix}{name} Se (%)'] = p['Se'] * 100
        row[f'{prefix}{name} +P (%)'] = p['+P'] * 100
    return row
