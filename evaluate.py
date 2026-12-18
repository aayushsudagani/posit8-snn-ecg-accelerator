"""
evaluate.py — Metrics, Verification & Paper Figure Generation
============================================================
Implements:
1. Final DS2 test evaluation of every trained checkpoint, reported the AAMI way:
   per-class Sensitivity / +P, macro-F1 over N,S,V,F, plus the always-'N'
   baseline (accuracy alone is misleading: ~89% of DS2 beats are Normal).
2. 5x5 Confusion Matrix per number system.
3. Quantization error measured correctly: the SAME FP32-trained weights are run
   under every number system (post-training quantization) and the membrane
   potentials are compared with FP32. (Comparing separately trained networks,
   as before, measures different weights, not quantization error.)
4. Membrane potential vs. time plot for one test beat.
5. CSV + Markdown report written as UTF-8 (fixes the Windows cp1252 crash).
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
import torch

from data_loader import get_test_loader, CLASS_NAMES
from spike_encoder import make_encoder
from fc_snn import FCSNN
from metrics import aami_metrics, format_metrics, metrics_to_row

ALL_MODES = ['fp32', 'bf16', 'fix16', 'posit8_es0', 'posit8_es1', 'posit8_es2']
MODE_ES = {'posit8_es0': 0, 'posit8_es1': 1, 'posit8_es2': 2}
COLORS = {'fp32': '#1f77b4', 'bf16': '#9467bd', 'fix16': '#ff7f0e',
          'posit8_es0': '#d62728', 'posit8_es1': '#2ca02c', 'posit8_es2': '#17becf'}
STYLES = {'fp32': '-', 'bf16': ':', 'fix16': '--', 'posit8_es0': '-.', 'posit8_es1': '-', 'posit8_es2': '--'}


def plot_confusion_matrix(cm, classes, title, save_path, cmap=plt.cm.Blues):
    """Plots and saves row-normalized confusion matrix with annotations."""
    cm_norm = cm.astype('float') / (cm.sum(axis=1)[:, np.newaxis] + 1e-12)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm_norm, interpolation='nearest', cmap=cmap, vmin=0.0, vmax=1.0)
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=classes,
        yticklabels=classes,
        title=title,
        ylabel='True Label',
        xlabel='Predicted Label'
    )

    thresh = cm_norm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, f"{cm[i, j]}\n({cm_norm[i, j]*100:.1f}%)",
                ha="center", va="center",
                color="white" if cm_norm[i, j] > thresh else "black",
                fontsize=9
            )
    fig.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"  Saved confusion matrix plot to {save_path}")


def build_model_from_ckpt(ckpt: dict, mode: str = None, device: str = 'cpu'):
    """Builds FCSNN + encoder from a checkpoint (mode can be overridden for PTQ)."""
    mode = mode or ckpt.get('mode', 'posit8_es1')
    es = MODE_ES.get(mode, ckpt.get('es', 1))
    timesteps = ckpt.get('timesteps', 25)
    in_dim = ckpt.get('input_dim', ckpt['state_dict']['fc1.weight'].shape[1])
    # Old checkpoints (before Oct 2026) used the float encoder
    encoder = make_encoder(ckpt.get('encoder', 'float_rate'), timesteps).to(device)
    model = FCSNN(
        input_dim=in_dim, hidden1_dim=256, hidden2_dim=128, output_dim=5,
        beta=0.9, threshold=1.0, mode=mode, es=es, frac_bits=ckpt.get('frac_bits', 12)
    ).to(device)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    return model, encoder, timesteps


def predict(model, encoder, loader, device='cpu'):
    preds, targets = [], []
    with torch.no_grad():
        for data, y in loader:
            spike_counts, _ = model(encoder(data.to(device)), record_states=False)
            preds.extend(torch.argmax(spike_counts, dim=1).cpu().numpy())
            targets.extend(y.numpy())
    return np.array(targets), np.array(preds)


_LOADER_CACHE = {}


def test_loader_for(ckpt: dict, batch_size: int = 256):
    use_rr = bool(ckpt.get('use_rr', False))
    if use_rr not in _LOADER_CACHE:
        _LOADER_CACHE[use_rr] = get_test_loader(batch_size=batch_size, use_rr=use_rr)
    return _LOADER_CACHE[use_rr]


def evaluate_checkpoint(ckpt_path: str, test_loader=None, device: str = 'cpu'):
    """
    Loads checkpoint and evaluates on the DS2 test set.
    Returns (acc_percent, confusion_matrix, aami_metrics_dict, model, encoder, timesteps).
    (Third element used to be sklearn's classification_report; it is now the AAMI
     metrics dict from metrics.aami_metrics.)
    """
    ckpt = torch.load(ckpt_path, map_location=device)
    model, encoder, timesteps = build_model_from_ckpt(ckpt, device=device)
    if test_loader is None:
        test_loader = test_loader_for(ckpt)
    y_true, y_pred = predict(model, encoder, test_loader, device)
    m = aami_metrics(y_true, y_pred)
    return 100.0 * m['accuracy'], m['confusion_matrix'], m, model, encoder, timesteps


def quantization_error_ptq(fp32_ckpt_path: str, loader, device='cpu', n_beats: int = 256, out_dir='results'):
    """
    Correct quantization-error measurement: take the FP32-trained weights, run the
    same beats through every number system (post-training quantization), and
    compare membrane potentials + predictions with the FP32 run.
    """
    ckpt = torch.load(fp32_ckpt_path, map_location=device)
    data, targets = next(iter(loader))
    data = data[:n_beats].to(device)

    traces, preds = {}, {}
    for mode in ALL_MODES:
        model, encoder, timesteps = build_model_from_ckpt(ckpt, mode=mode, device=device)
        with torch.no_grad():
            counts, states = model(encoder(data), record_states=True)
        traces[mode] = {'v_out': states['v_out'].cpu().numpy(), 'v_h1': states['v_h1'].cpu().numpy()}
        preds[mode] = torch.argmax(counts, dim=1).cpu().numpy()

    ref = traces['fp32']
    results = {}
    for mode in ALL_MODES:
        if mode == 'fp32':
            continue
        mse_h1 = float(np.mean((traces[mode]['v_h1'] - ref['v_h1']) ** 2))
        mse_out = float(np.mean((traces[mode]['v_out'] - ref['v_out']) ** 2))
        agree = float(np.mean(preds[mode] == preds['fp32']) * 100.0)
        results[mode] = {'mse_h1': mse_h1, 'mse_out': mse_out, 'mse_total': (mse_h1 + mse_out) / 2.0,
                         'pred_agreement_pct': agree}

    # Membrane trace plot for the first beat, true-class output neuron
    target_class = int(targets[0].item())
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for mode in ALL_MODES:
        v = traces[mode]['v_out'][:, 0, target_class]
        ax.plot(np.arange(len(v)), v, label=mode.upper(), color=COLORS[mode], linestyle=STYLES[mode], linewidth=2.0)
    ax.axhline(1.0, color='red', linestyle=':', label='Threshold V_th = 1.0')
    ax.set_title(f"Output membrane potential, same FP32 weights under each number system\n"
                 f"(test beat 0, class {CLASS_NAMES[target_class]})", fontsize=11)
    ax.set_xlabel("Timestep (t)")
    ax.set_ylabel("Membrane Potential V(t)")
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend(loc='best', fontsize=8)
    fig.tight_layout()
    path = os.path.join(out_dir, 'membrane_potential_comparison.png')
    plt.savefig(path, dpi=300)
    plt.close()
    print(f"  Saved membrane potential plot to {path}")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    names = list(results.keys())
    vals = [results[k]['mse_total'] for k in names]
    bars = ax.bar([k.upper() for k in names], vals, color=[COLORS[k] for k in names], width=0.55)
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f"{h:.2e}", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3),
                    textcoords="offset points", ha='center', va='bottom', fontsize=9)
    ax.set_ylabel("Membrane MSE vs FP32 (same weights, PTQ)")
    ax.set_title(f"Quantization error of FP32-trained weights ({len(data)} test beats)")
    ax.grid(axis='y', linestyle='--', alpha=0.6)
    fig.tight_layout()
    path = os.path.join(out_dir, 'quantization_mse.png')
    plt.savefig(path, dpi=300)
    plt.close()
    print(f"  Saved quantization MSE bar plot to {path}")
    return results


def run_full_evaluation(models_dir: str = 'models', out_dir: str = 'results'):
    import pandas as pd
    os.makedirs(out_dir, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n========================================================")
    print(f"Final evaluation on AAMI DS2 test set (Device: {device})")
    print(f"========================================================")

    metrics_summary = {}
    csv_rows = []
    for mode in ALL_MODES:
        ckpt_path = os.path.join(models_dir, f"snn_{mode}.pt")
        if not os.path.exists(ckpt_path):
            print(f"  Checkpoint not found for {mode.upper()}: {ckpt_path} (skipping)")
            continue

        acc, cm, m, model, encoder, timesteps = evaluate_checkpoint(ckpt_path, device=device)
        metrics_summary[mode] = m
        print(format_metrics(m, title=f"\n[{mode.upper()}]"))
        plot_confusion_matrix(cm, CLASS_NAMES,
                              f"{mode.upper()} SNN | Acc {acc:.2f}% | Macro-F1 {m['macro_f1']:.3f}",
                              os.path.join(out_dir, f"confusion_matrix_{mode}.png"))

        n_weights = sum(p.numel() for p in model.parameters())
        bits = 32 if mode == 'fp32' else (16 if mode in ['bf16', 'fix16'] else 8)
        row = {'Number System': mode.upper(), 'Bits': bits, 'Weights': n_weights,
               'Weight Memory (KB)': n_weights * bits / (8 * 1024.0)}
        row.update(metrics_to_row(m))
        csv_rows.append(row)

    # Correct quantization-error measurement (PTQ of the FP32 weights)
    mse_results = {}
    fp32_path = os.path.join(models_dir, 'snn_fp32.pt')
    if os.path.exists(fp32_path):
        loader = test_loader_for(torch.load(fp32_path, map_location='cpu'))
        mse_results = quantization_error_ptq(fp32_path, loader, device=device, out_dir=out_dir)
        for row in csv_rows:
            r = mse_results.get(row['Number System'].lower())
            row['PTQ Membrane MSE vs FP32'] = r['mse_total'] if r else 0.0
            row['PTQ Prediction Agreement vs FP32 (%)'] = r['pred_agreement_pct'] if r else 100.0

    csv_path = os.path.join(out_dir, 'accuracy_comparison_table.csv')
    pd.DataFrame(csv_rows).to_csv(csv_path, index=False)
    print(f"\n  Saved metrics table to {csv_path}")

    report_path = os.path.join(out_dir, 'benchmark_summary_report.md')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("# Benchmark Summary: ECG SNN across number systems (AAMI DS2 test set)\n\n")
        f.write("Model selection used a patient-level validation split of DS1; DS2 was evaluated once.\n\n")
        f.write("| Number System | Bits | Weight Mem (KB) | Acc (%) | Always-N Acc (%) | Macro-F1 (NSVF) | S Se/+P (%) | V Se/+P (%) | F Se/+P (%) |\n")
        f.write("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")
        for row in csv_rows:
            f.write(f"| {row['Number System']} | {row['Bits']} | {row['Weight Memory (KB)']:.1f} | "
                    f"{row['Accuracy (%)']:.2f} | {row['Majority Baseline (%)']:.2f} | {row['Macro F1 (NSVF)']:.4f} | "
                    f"{row['S Se (%)']:.1f} / {row['S +P (%)']:.1f} | {row['V Se (%)']:.1f} / {row['V +P (%)']:.1f} | "
                    f"{row['F Se (%)']:.1f} / {row['F +P (%)']:.1f} |\n")
        if mse_results:
            f.write("\n## Quantization error (FP32 weights, post-training quantization)\n\n")
            f.write("| Number System | Membrane MSE vs FP32 | Prediction agreement with FP32 (%) |\n| :--- | :---: | :---: |\n")
            for mode, r in mse_results.items():
                f.write(f"| {mode.upper()} | {r['mse_total']:.3e} | {r['pred_agreement_pct']:.1f} |\n")
        f.write("\nNotes: weight memory is computed from the parameter count; FPGA LUT/FF/DSP/power numbers "
                "must come from the Vivado utilization and power reports.\n")
    print(f"  Saved benchmark summary report to {report_path}")
    return metrics_summary, mse_results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Evaluate trained models on DS2")
    parser.add_argument('--models-dir', type=str, default='models')
    parser.add_argument('--out-dir', type=str, default='results')
    args = parser.parse_args()
    run_full_evaluation(args.models_dir, args.out_dir)
