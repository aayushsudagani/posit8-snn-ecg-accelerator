"""
evaluate_stdp.py — Evaluation & Comparative Analysis (SGBP vs. STDP)
====================================================================
1. Final DS2 test evaluation of all STDP checkpoints (AAMI metrics: per-class
   Se/+P, macro-F1 over N,S,V,F, always-'N' baseline).
2. 5x5 confusion matrices in results/stdp/.
3. SGBP vs STDP comparison table / chart (reads the SGBP CSV written by evaluate.py).
4. Reports are written as UTF-8 (fixes the Windows cp1252 crash).

Fixes vs. the previous version:
- Posit checkpoints are evaluated with their real es (the old code mapped every
  posit mode to 'posit8', which the quantizer treated as es=1).
- Whether the STDP model was warm-started from SGBP is shown in the report.
"""

try:  # Windows consoles default to cp1252; avoid UnicodeEncodeError on emoji/log output
    import sys as _sys
    _sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    _sys.stderr.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

import os
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import torch

from data_loader import CLASS_NAMES
from metrics import format_metrics, metrics_to_row
from evaluate import evaluate_checkpoint, plot_confusion_matrix, ALL_MODES


def plot_sgbp_vs_stdp_chart(rows: list, out_path: str):
    """Grouped bar chart of test macro-F1 (NSVF): SGBP vs STDP."""
    labels = [r['Number System'] for r in rows]
    sgbp = [r['SGBP Macro F1 (NSVF)'] for r in rows]
    stdp = [r['STDP Macro F1 (NSVF)'] for r in rows]
    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(9, 5))
    r1 = ax.bar(x - width / 2, sgbp, width, label='SGBP (Backprop)', color='#1f77b4')
    r2 = ax.bar(x + width / 2, stdp, width, label='STDP', color='#2ca02c')
    ax.set_ylabel('Test macro-F1 over N, S, V, F (AAMI DS2)')
    ax.set_title('SGBP vs STDP across number systems')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1)
    ax.legend(loc='upper right')
    ax.grid(axis='y', linestyle='--', alpha=0.6)
    for rects in (r1, r2):
        for rect in rects:
            h = rect.get_height()
            ax.annotate(f'{h:.2f}', xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 3),
                        textcoords="offset points", ha='center', va='bottom', fontsize=8)
    fig.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"  Saved SGBP vs. STDP chart to {out_path}")


def run_full_stdp_evaluation(stdp_models_dir: str = 'models/stdp', sgbp_csv: str = 'results/accuracy_comparison_table.csv', out_dir: str = 'results/stdp'):
    os.makedirs(out_dir, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print("\n" + "=" * 64)
    print(f"STDP evaluation on AAMI DS2 test set (Device: {device})")
    print("=" * 64)

    sgbp = {}
    if os.path.exists(sgbp_csv):
        df = pd.read_csv(sgbp_csv)
        if 'Macro F1 (NSVF)' in df.columns:
            for _, row in df.iterrows():
                sgbp[str(row['Number System']).strip().lower()] = row
        else:
            print(f"  {sgbp_csv} is from the old evaluate.py (no AAMI columns) — re-run evaluate.py first.")

    rows = []
    for mode in ALL_MODES:
        ckpt_path = os.path.join(stdp_models_dir, f"snn_stdp_{mode}.pt")
        if not os.path.exists(ckpt_path):
            print(f"  STDP checkpoint not found for {mode.upper()}: {ckpt_path} (skipping)")
            continue
        warm = bool(torch.load(ckpt_path, map_location='cpu').get('init_from_sgbp', True))
        acc, cm, m, _, _, _ = evaluate_checkpoint(ckpt_path, device=device)
        print(format_metrics(m, title=f"\n[STDP {mode.upper()}]{' (warm-started from SGBP)' if warm else ''}"))
        plot_confusion_matrix(cm, CLASS_NAMES, f"STDP {mode.upper()} | Acc {acc:.2f}% | Macro-F1 {m['macro_f1']:.3f}",
                              os.path.join(out_dir, f"confusion_matrix_stdp_{mode}.png"))

        s = sgbp.get(mode)
        row = {
            'Number System': mode.upper(),
            'STDP warm-started from SGBP': warm,
            'SGBP Accuracy (%)': float(s['Accuracy (%)']) if s is not None else float('nan'),
            'SGBP Macro F1 (NSVF)': float(s['Macro F1 (NSVF)']) if s is not None else float('nan'),
        }
        row.update(metrics_to_row(m, prefix='STDP '))
        rows.append(row)

    if not rows:
        return []

    comp_csv = os.path.join(out_dir, 'sgbp_vs_stdp_comparison.csv')
    pd.DataFrame(rows).to_csv(comp_csv, index=False)
    print(f"\n  Saved SGBP vs. STDP comparison table to {comp_csv}")
    plot_sgbp_vs_stdp_chart(rows, os.path.join(out_dir, 'sgbp_vs_stdp_accuracy_chart.png'))

    report_path = os.path.join(out_dir, 'sgbp_vs_stdp_report.md')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("# SGBP vs. STDP on AAMI DS2 (test set)\n\n")
        f.write("Both selected on a patient-level validation split of DS1 (macro-F1), DS2 evaluated once.\n\n")
        f.write("| Number System | STDP init | SGBP Macro-F1 | STDP Macro-F1 | STDP Acc (%) | Always-N Acc (%) | STDP S Se (%) | STDP V Se (%) | STDP F Se (%) |\n")
        f.write("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")
        for r in rows:
            f.write(f"| {r['Number System']} | {'SGBP warm start' if r['STDP warm-started from SGBP'] else 'random'} | "
                    f"{r['SGBP Macro F1 (NSVF)']:.4f} | {r['STDP Macro F1 (NSVF)']:.4f} | {r['STDP Accuracy (%)']:.2f} | "
                    f"{r['STDP Majority Baseline (%)']:.2f} | {r['STDP S Se (%)']:.1f} | {r['STDP V Se (%)']:.1f} | {r['STDP F Se (%)']:.1f} |\n")
        f.write("\nA warm-started model is 'SGBP + STDP fine-tuning'; only randomly initialised runs measure STDP learning.\n")
    print(f"  Saved report to {report_path}")
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Evaluate STDP models and compare with SGBP")
    parser.add_argument('--models-dir', type=str, default='models/stdp')
    parser.add_argument('--sgbp-csv', type=str, default='results/accuracy_comparison_table.csv')
    parser.add_argument('--out-dir', type=str, default='results/stdp')
    args = parser.parse_args()
    run_full_stdp_evaluation(args.models_dir, args.sgbp_csv, args.out_dir)
