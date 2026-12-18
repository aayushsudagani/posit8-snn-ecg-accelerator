"""
evaluate.py — Phase 2 Spiking rMLP Benchmark Evaluation
======================================================
Final evaluation of all trained rMLP checkpoints on the AAMI DS2 test set.
Generates:
1. AAMI metrics per number system: per-class Se / +P, macro-F1 over N,S,V,F,
   and the always-'N' baseline (accuracy alone is misleading on MIT-BIH).
2. 5x5 confusion matrices.
3. Quantization error measured correctly: the SAME FP32 weights are run under
   each number system (post-training quantization) and compared with FP32.
4. CSV metrics table & Markdown report (UTF-8).
"""

import os
import sys
from pathlib import Path
root = Path(__file__).resolve().parent
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import torch

from modules.fc_snn import SpikingRMLP
from modules.spike_encoder import DeltaModulationEncoder
from modules.data_loader import get_phase2_data_loaders
from modules.metrics import aami_metrics, format_metrics, metrics_to_row
import config

MODE_ES = {'posit8_es0': 0, 'posit8_es1': 1, 'posit8_es2': 2}
COLORS = {'fp32': '#1f77b4', 'posit8_es1': '#2ca02c', 'posit8_es2': '#17becf',
          'posit8_es0': '#d62728', 'fix16': '#ff7f0e', 'bf16': '#9467bd'}


def plot_confusion_matrix(cm, classes, title, save_path, cmap=plt.cm.Blues):
    """Plots and saves normalized confusion matrix with cell annotations."""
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
        ylabel='True Cardiac Label',
        xlabel='Predicted Label'
    )

    thresh = cm_norm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, f"{cm[i, j]}\n({cm_norm[i, j]*100:.1f}%)",
                ha="center", va="center",
                color="white" if cm_norm[i, j] > thresh else "black",
                fontsize=8.5
            )
    fig.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"  Saved confusion matrix plot to {save_path}")


def build_model_from_ckpt(ckpt: dict, mode: str = None, device: str = 'cpu'):
    mode = mode or ckpt.get('mode', 'fp32')
    es = MODE_ES.get(mode, ckpt.get('es', 1))
    in_dim = ckpt.get('input_dim', ckpt['state_dict']['fc1.weight'].shape[1])
    encoder = DeltaModulationEncoder(timesteps=config.TIMESTEPS, threshold=config.DELTA_THRESHOLD).to(device)
    model = SpikingRMLP(input_dim=in_dim, hidden1_dim=config.HIDDEN1_DIM, hidden2_dim=config.HIDDEN2_DIM,
                        output_dim=config.OUTPUT_DIM, beta=config.BETA, threshold=config.THRESHOLD,
                        mode=mode, es=es).to(device)
    model.load_state_dict(ckpt['state_dict'])
    model.set_mode(mode, es=es)
    model.eval()
    return model, encoder


_TEST_LOADERS = {}


def test_loader_for(ckpt: dict):
    use_rr = bool(ckpt.get('use_rr', False))
    if use_rr not in _TEST_LOADERS:
        _, _, te, _ = get_phase2_data_loaders(batch_size=config.BATCH_SIZE, use_smote=False, use_rr=use_rr)
        _TEST_LOADERS[use_rr] = te
    return _TEST_LOADERS[use_rr]


def evaluate_checkpoint(ckpt_path: str, test_loader=None, device: str = 'cpu'):
    """
    Evaluates a checkpoint on DS2.
    Returns (acc %, confusion_matrix, aami_metrics dict, avg_spike_rate %, model, encoder).
    """
    ckpt = torch.load(ckpt_path, map_location=device)
    model, encoder = build_model_from_ckpt(ckpt, device=device)
    if test_loader is None:
        test_loader = test_loader_for(ckpt)

    all_preds, all_targets = [], []
    total_spikes = total_neuron_steps = 0.0
    with torch.no_grad():
        for data, targets in test_loader:
            spike_counts, states = model(encoder(data.to(device)), record_states=False)
            all_preds.extend(torch.argmax(spike_counts, dim=1).cpu().numpy())
            all_targets.extend(targets.numpy())
            b = len(targets)
            total_spikes += states['spikes_h1_count'] + states['spikes_h2_count'] + spike_counts.sum().item()
            total_neuron_steps += b * config.TIMESTEPS * (config.HIDDEN1_DIM + config.HIDDEN2_DIM + config.OUTPUT_DIM)

    m = aami_metrics(np.array(all_targets), np.array(all_preds))
    avg_spike_rate = 100.0 * total_spikes / total_neuron_steps if total_neuron_steps else 0.0
    return 100.0 * m['accuracy'], m['confusion_matrix'], m, avg_spike_rate, model, encoder


# Backwards-compatible name used by older helper scripts
evaluate_phase2_checkpoint = evaluate_checkpoint


def quantization_error_ptq(fp32_ckpt_path: str, loader, device='cpu', n_beats: int = 256, out_dir=str(config.RESULTS_DIR)):
    """Runs the SAME FP32 weights under every number system and compares with FP32."""
    ckpt = torch.load(fp32_ckpt_path, map_location=device)
    data, targets = next(iter(loader))
    data = data[:n_beats].to(device)
    traces, preds = {}, {}
    for mode in config.NUMBER_SYSTEMS:
        model, encoder = build_model_from_ckpt(ckpt, mode=mode, device=device)
        with torch.no_grad():
            counts, states = model(encoder(data), record_states=True)
        traces[mode] = {'v_out': states['v_out'].cpu().numpy(), 'v_h1': states['v_h1'].cpu().numpy()}
        preds[mode] = torch.argmax(counts, dim=1).cpu().numpy()

    results = {}
    for mode in config.NUMBER_SYSTEMS:
        if mode == 'fp32':
            continue
        mse_h1 = float(np.mean((traces[mode]['v_h1'] - traces['fp32']['v_h1']) ** 2))
        mse_out = float(np.mean((traces[mode]['v_out'] - traces['fp32']['v_out']) ** 2))
        results[mode] = {'mse_total': (mse_h1 + mse_out) / 2.0,
                         'pred_agreement_pct': float(np.mean(preds[mode] == preds['fp32']) * 100.0)}

    target_class = int(targets[0].item())
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    for mode in config.NUMBER_SYSTEMS:
        ax.plot(np.arange(config.TIMESTEPS), traces[mode]['v_out'][:, 0, target_class], label=mode.upper(),
                color=COLORS.get(mode, 'black'), linewidth=1.6)
    ax.axhline(1.0, color='red', linestyle=':', label='Threshold V_th = 1.0')
    ax.set_title(f"rMLP output membrane potential, FP32 weights under each number system (class {config.CLASS_NAMES[target_class]})", fontsize=10)
    ax.set_xlabel("Timestep (t)")
    ax.set_ylabel("Membrane Potential V(t)")
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend(loc='best', fontsize=8)
    fig.tight_layout()
    plt.savefig(os.path.join(out_dir, 'membrane_potential_rmlp.png'), dpi=300)
    plt.close()

    fig, ax = plt.subplots(figsize=(8, 4.5))
    names = list(results.keys())
    bars = ax.bar([k.upper() for k in names], [results[k]['mse_total'] for k in names],
                  color=[COLORS.get(k, '#2ca02c') for k in names], width=0.55)
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f"{h:.2e}", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3),
                    textcoords="offset points", ha='center', va='bottom', fontsize=9)
    ax.set_ylabel("Membrane MSE vs FP32 (same weights, PTQ)")
    ax.set_title(f"Phase 2 quantization error ({len(data)} test beats)")
    ax.grid(axis='y', linestyle='--', alpha=0.6)
    fig.tight_layout()
    path = os.path.join(out_dir, 'quantization_mse_rmlp.png')
    plt.savefig(path, dpi=300)
    plt.close()
    print(f"  Saved quantization MSE plot to {path}")
    return results


def run_full_phase2_evaluation(models_dir: str = str(config.MODELS_DIR), out_dir: str = str(config.RESULTS_DIR)):
    """Final DS2 evaluation of all available Phase 2 models."""
    os.makedirs(out_dir, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print("\n========================================================")
    print(f"PHASE 2 FINAL EVALUATION ON AAMI DS2 (Device: {device})")
    print("========================================================")

    metrics_summary = {}
    csv_rows = []
    for mode in config.NUMBER_SYSTEMS:
        ckpt_path = os.path.join(models_dir, f"rmlp_{mode}.pt")
        if not os.path.exists(ckpt_path):
            print(f"  Checkpoint not found for {mode.upper()}: {ckpt_path} (skipping)")
            continue
        acc, cm, m, spike_rate, model, _ = evaluate_checkpoint(ckpt_path, device=device)
        metrics_summary[mode] = {'metrics': m, 'spike_rate': spike_rate}
        print(format_metrics(m, title=f"\n[{mode.upper()}] avg spike rate {spike_rate:.2f}%"))
        plot_confusion_matrix(cm, config.CLASS_NAMES, f"Phase 2 {mode.upper()} | Acc {acc:.2f}% | Macro-F1 {m['macro_f1']:.3f}",
                              os.path.join(out_dir, f"confusion_matrix_{mode}.png"))
        n_weights = sum(p.numel() for p in model.parameters())
        bits = 32 if mode == 'fp32' else (16 if mode in ['bf16', 'fix16'] else 8)
        row = {'Number System': mode.upper(), 'Bits': bits, 'Weights': n_weights,
               'Weight Memory (KB)': n_weights * bits / (8 * 1024.0), 'Average Spike Rate (%)': spike_rate}
        row.update(metrics_to_row(m))
        csv_rows.append(row)

    mse_results = {}
    fp32_path = os.path.join(models_dir, 'rmlp_fp32.pt')
    if os.path.exists(fp32_path):
        loader = test_loader_for(torch.load(fp32_path, map_location='cpu'))
        mse_results = quantization_error_ptq(fp32_path, loader, device=device, out_dir=out_dir)
        for row in csv_rows:
            r = mse_results.get(row['Number System'].lower())
            row['PTQ Membrane MSE vs FP32'] = r['mse_total'] if r else 0.0
            row['PTQ Prediction Agreement vs FP32 (%)'] = r['pred_agreement_pct'] if r else 100.0

    csv_path = os.path.join(out_dir, 'accuracy_comparison_table.csv')
    pd.DataFrame(csv_rows).to_csv(csv_path, index=False)
    print(f"  Saved Phase 2 CSV table to {csv_path}")

    report_path = os.path.join(out_dir, 'phase2_benchmark_report.md')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("# Phase 2 Benchmark: Spiking rMLP + SMOTE + sparsity (AAMI DS2 test set)\n\n")
        f.write("Model selection: patient-level validation split of DS1 (macro-F1 over N,S,V,F). DS2 evaluated once.\n\n")
        f.write("| Number System | Bits | Weight Mem (KB) | Acc (%) | Always-N Acc (%) | Macro-F1 (NSVF) | S Se/+P (%) | V Se/+P (%) | F Se/+P (%) | Spike Rate (%) |\n")
        f.write("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")
        for r in csv_rows:
            f.write(f"| {r['Number System']} | {r['Bits']} | {r['Weight Memory (KB)']:.1f} | {r['Accuracy (%)']:.2f} | "
                    f"{r['Majority Baseline (%)']:.2f} | {r['Macro F1 (NSVF)']:.4f} | {r['S Se (%)']:.1f} / {r['S +P (%)']:.1f} | "
                    f"{r['V Se (%)']:.1f} / {r['V +P (%)']:.1f} | {r['F Se (%)']:.1f} / {r['F +P (%)']:.1f} | {r['Average Spike Rate (%)']:.2f} |\n")
        if mse_results:
            f.write("\n## Quantization error (FP32 weights, post-training quantization)\n\n")
            f.write("| Number System | Membrane MSE vs FP32 | Prediction agreement (%) |\n| :--- | :---: | :---: |\n")
            for mode, r in mse_results.items():
                f.write(f"| {mode.upper()} | {r['mse_total']:.3e} | {r['pred_agreement_pct']:.1f} |\n")
    print(f"  Saved Phase 2 benchmark report to {report_path}")
    return metrics_summary


if __name__ == '__main__':
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass
    run_full_phase2_evaluation()
