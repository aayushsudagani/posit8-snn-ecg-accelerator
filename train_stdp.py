"""
train_stdp.py — Master STDP Training Engine for Spiking Neural Networks
========================================================================
Implements:
1. Biologically plausible Spike-Timing-Dependent Plasticity (STDP) training
   across all 6 number systems:
   - FP32: Standard 32-bit Floating Point
   - Fixed-Point 16: Signed 16-bit Fixed-Point (Q4.12)
   - Posit 8-bit (es=0): Tapered 8-bit posit with es=0
   - Posit 8-bit (es=1): Tapered 8-bit posit with es=1 [Flagship]
   - Posit 8-bit (es=2): Tapered 8-bit posit with es=2
   - BF16: 16-bit Brain Floating-Point
   - 'all': Trains all 6 configurations sequentially and reports comparison table!
2. In-loop quantization during local synaptic weight updates.
3. Supervised teacher modulation for output classification into 5 AAMI classes.
4. Early stopping, learning rate decay, and checkpoint selection on a patient-level
   VALIDATION split of DS1 (val macro-F1). DS2 is evaluated once at the end.
   By default training starts from random weights (pure STDP). Use
   --init-from-sgbp to start from the backprop checkpoint, and report it as
   "SGBP + STDP fine-tuning", not as STDP.
5. Full compatibility with FCSNN state_dict for seamless evaluation and RTL export.
"""

try:  # Windows consoles default to cp1252; avoid UnicodeEncodeError on emoji/log output
    import sys as _sys
    _sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    _sys.stderr.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

import os
os.environ.setdefault('MPLCONFIGDIR', '/tmp/matplotlib_cache')
import time
import argparse
import random
import numpy as np
import torch
from typing import Dict, List, Tuple
from data_loader import get_data_loaders, CLASS_NAMES, input_dim_for
from metrics import aami_metrics, format_metrics
from spike_encoder import DeltaModulationEncoder
from stdp import STDPNetwork
from fc_snn import FCSNN


MODES_CATALOG = {
    'fp32': {
        'canonical': 'fp32',
        'display_name': 'FP32 (Floating-Point 32-bit)',
        'precision_bits': 32,
        'default_es': 1,
        'aliases': ['fp32', 'float32', 'standard', 'fp']
    },
    'fix16': {
        'canonical': 'fix16',
        'display_name': 'Fixed-Point 16-bit (Q4.12)',
        'precision_bits': 16,
        'default_es': 1,
        'aliases': ['fix16', 'fixedpoint16', 'fixed_point_16', 'fixed16', 'fix_16', 'fixed-point-16']
    },
    'posit8_es0': {
        'canonical': 'posit8_es0',
        'display_name': 'Posit 8-bit (es=0)',
        'precision_bits': 8,
        'default_es': 0,
        'aliases': ['posit8_es0', 'posit8_0', 'posit_8_0', 'posit8,0', 'es0', 'posit 8,0', 'posit 8 0']
    },
    'posit8_es1': {
        'canonical': 'posit8_es1',
        'display_name': 'Posit 8-bit (es=1) [Flagship]',
        'precision_bits': 8,
        'default_es': 1,
        'aliases': ['posit8_es1', 'posit8_1', 'posit_8_1', 'posit8,1', 'es1', 'posit8', 'posit 8,1', 'posit 8 1']
    },
    'posit8_es2': {
        'canonical': 'posit8_es2',
        'display_name': 'Posit 8-bit (es=2)',
        'precision_bits': 8,
        'default_es': 2,
        'aliases': ['posit8_es2', 'posit8_2', 'posit_8_2', 'posit8,2', 'es2', 'posit 8,2', 'posit 8 2']
    },
    'bf16': {
        'canonical': 'bf16',
        'display_name': 'Brain Floating-Point 16-bit (BF16)',
        'precision_bits': 16,
        'default_es': 1,
        'aliases': ['bf16', 'bfloat16', 'brainfloat16', 'brain_floating', 'brain_floating_16', 'brain floating']
    }
}

ALL_CANONICAL_MODES = ['fp32', 'fix16', 'posit8_es0', 'posit8_es1', 'posit8_es2', 'bf16']


def normalize_mode(raw_mode: str) -> str:
    """Normalizes raw input string into canonical mode key or 'all'/'remaining'."""
    if raw_mode is None:
        return 'all'
    clean = raw_mode.strip().lower().replace('-', '_').replace(' ', '_').replace(',', '_')
    if clean in ['all', 'all_models', 'suite']:
        return 'all'
    if clean in ['remaining', 'rest', 'others']:
        return 'remaining'

    for key, spec in MODES_CATALOG.items():
        for alias in spec['aliases']:
            alias_clean = alias.strip().lower().replace('-', '_').replace(' ', '_').replace(',', '_')
            if clean == alias_clean:
                return key
    return clean


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_stdp(model: STDPNetwork, encoder: DeltaModulationEncoder, test_loader, device: str = 'cpu'):
    """Evaluates STDP network on a loader. Returns (acc %, macro-F1 NSVF, aami_metrics dict)."""
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for data, targets in test_loader:
            data = data.to(device)
            spikes_in = encoder(data)
            out_counts, _ = model.forward_pass(spikes_in, train_stdp=False)
            preds = torch.argmax(out_counts, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.numpy())

    m = aami_metrics(np.array(all_targets), np.array(all_preds))
    return 100.0 * m['accuracy'], m['macro_f1'], m


def train_single_stdp_model(
    canonical_mode: str,
    epochs: int = 100,
    batch_size: int = 256,
    lr: float = 4e-5,
    timesteps: int = 25,
    patience: int = 10,
    frac_bits: int = 12,
    save_dir: str = 'models/stdp',
    device: str = None,
    init_from_sgbp: bool = False,
    use_rr: bool = False,
    val_records=None,
) -> Dict:
    """Trains a single model using STDP."""
    spec = MODES_CATALOG[canonical_mode]
    es = spec['default_es']
    display_name = spec['display_name']

    set_seed(42)
    os.makedirs(save_dir, exist_ok=True)

    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print(f"\n{'=' * 64}", flush=True)
    print(f"🧠 Training Model with STDP: {display_name.upper()}", flush=True)
    print(f"   Canonical: {canonical_mode} | Device: {device} | Timesteps: {timesteps} | ES: {es}", flush=True)
    print(f"{'=' * 64}", flush=True)

    train_loader, val_loader, test_loader, _ = get_data_loaders(
        batch_size=batch_size, balanced_sampling=True, use_rr=use_rr, val_records=val_records)
    encoder = DeltaModulationEncoder(timesteps=timesteps, threshold=0.5).to(device)
    in_dim = input_dim_for(use_rr)

    # Use the canonical mode directly. (Previously all posit modes were mapped to
    # 'posit8', which the quantizer silently treated as es=1.)
    base_mode = canonical_mode

    model = STDPNetwork(
        input_dim=in_dim,
        hidden1_dim=256,
        hidden2_dim=128,
        output_dim=5,
        beta=0.9,
        threshold=1.0,
        mode=base_mode,
        es=es,
        frac_bits=frac_bits,
        lr_ltp=lr,
        lr_ltd=lr * 0.8,
        device=device
    )

    # Optional warm start from the backprop (SGBP) checkpoint.
    # NOTE: a warm-started model is "SGBP + STDP fine-tuning", not pure STDP.
    if init_from_sgbp:
        base_ckpt = os.path.join('models', f"snn_{canonical_mode}.pt")
        if not os.path.exists(base_ckpt):
            base_ckpt = os.path.join('models', 'snn_fp32.pt')
        if os.path.exists(base_ckpt):
            init_state = torch.load(base_ckpt, map_location=device)['state_dict']
            if init_state['fc1.weight'].shape[1] != in_dim:
                raise ValueError(f"{base_ckpt} has input_dim {init_state['fc1.weight'].shape[1]}, expected {in_dim} (check --rr)")
            model.load_from_state_dict(init_state)
            print(f"  Warm start: loaded SGBP weights from {base_ckpt}")
        else:
            print("  --init-from-sgbp given but no SGBP checkpoint found; starting from random weights")
    else:
        print("  Pure STDP: starting from random weights")

    checkpoint_path = os.path.join(save_dir, f"snn_stdp_{canonical_mode}.pt")
    best_val_acc = 0.0
    best_val_f1 = -1.0
    best_epoch = 0
    patience_counter = 0

    history = {
        'train_acc': [],
        'val_acc': [],
        'val_f1': [],
        'rates': [],
        'best_val_acc': 0.0,
        'best_val_f1': 0.0,
        'best_epoch': 0,
        'train_time': 0.0
    }

    start_time = time.time()
    current_lr = lr
    plateau_counter = 0

    for epoch in range(1, epochs + 1):
        ep_start = time.time()
        correct_train = 0
        total_train = 0
        last_rates = {}

        model.syn1.lr_ltp = current_lr
        model.syn1.lr_ltd = current_lr * 0.8
        model.syn2.lr_ltp = current_lr
        model.syn2.lr_ltd = current_lr * 0.8
        model.syn3.lr_ltp = current_lr * 1.5
        model.syn3.lr_ltd = current_lr * 1.2

        # STDP Online Training over mini-batches
        for batch_idx, (data, targets) in enumerate(train_loader):
            data, targets = data.to(device), targets.to(device)
            spikes_in = encoder(data)

            out_counts, rates = model.forward_pass(spikes_in, targets=targets, train_stdp=True)
            last_rates = rates

            preds = torch.argmax(out_counts, dim=1)
            correct_train += (preds == targets).sum().item()
            total_train += len(targets)

        train_acc = 100.0 * correct_train / total_train
        val_acc, val_f1, _ = evaluate_stdp(model, encoder, val_loader, device=device)
        ep_time = time.time() - ep_start

        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        history['val_f1'].append(val_f1)
        history['rates'].append(last_rates)

        print(
            f"Epoch {epoch:02d}/{epochs:02d} [{ep_time:.1f}s] | "
            f"Train Acc: {train_acc:.2f}% | "
            f"Val Acc: {val_acc:.2f}% | Val Macro F1: {val_f1:.4f} | "
            f"Firing Rates: [H1: {last_rates.get('rate_h1', 0):.1f}%, "
            f"H2: {last_rates.get('rate_h2', 0):.1f}%, "
            f"Out: {last_rates.get('rate_out', 0):.1f}%]",
            flush=True
        )

        # Check for improvement
        # Select on VALIDATION macro-F1 (accuracy rewards predicting 'N' for everything)
        if val_f1 > best_val_f1:
            best_val_acc = val_acc
            best_val_f1 = val_f1
            best_epoch = epoch
            patience_counter = 0
            plateau_counter = 0

            save_payload = {
                'epoch': epoch,
                'mode': canonical_mode,
                'algorithm': 'STDP',
                'state_dict': model.get_fcsnn_state_dict(),
                'val_acc': val_acc,
                'val_f1': val_f1,
                'selection': 'val_macro_f1_NSVF',
                'init_from_sgbp': init_from_sgbp,
                'use_rr': use_rr,
                'input_dim': in_dim,
                'history': history,
                'es': es,
                'frac_bits': frac_bits,
                'timesteps': timesteps
            }

            torch.save(save_payload, checkpoint_path)
            print(f"  Saved Best STDP Checkpoint -> {checkpoint_path} (Val Acc: {val_acc:.2f}%, Val Macro-F1: {val_f1:.4f})")
        else:
            patience_counter += 1
            plateau_counter += 1
            if plateau_counter >= 4:
                current_lr = max(current_lr * 0.5, 1e-6)
                plateau_counter = 0
                print(f"  📉 Learning rate reduced to {current_lr:.2e} (Plateau)")
            if patience_counter >= patience:
                print(f"\n[Early Stopping Triggered] No improvement in validation macro-F1 for {patience} epochs. Stopping.")
                break

    total_time = time.time() - start_time
    history['best_val_acc'] = best_val_acc
    history['best_val_f1'] = best_val_f1
    history['best_epoch'] = best_epoch
    history['train_time'] = total_time

    # Final one-time DS2 test evaluation of the selected checkpoint
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_from_state_dict(ckpt['state_dict'])
    test_acc, test_f1, test_m = evaluate_stdp(model, encoder, test_loader, device=device)
    print(format_metrics(test_m, title=f"\nFINAL TEST (DS2) — STDP {display_name} (epoch {best_epoch})"))
    ckpt['test_acc'], ckpt['test_f1'] = test_acc, test_f1
    ckpt['test_metrics'] = {k: v for k, v in test_m.items() if k != 'confusion_matrix'}
    torch.save(ckpt, checkpoint_path)
    history['test_acc'], history['test_f1'] = test_acc, test_f1

    print(f"\nFinished STDP Training {display_name} in {total_time/60.0:.2f} min. Best Val Macro-F1: {best_val_f1:.4f} at Epoch {best_epoch} | Test Macro-F1: {test_f1:.4f}\n")
    return history


def train_all_stdp_models(modes: List[str], epochs: int = 100, batch_size: int = 256, lr: float = 4e-5, save_dir: str = 'models/stdp', **kw):
    results = {}
    print("\n" + "=" * 70)
    print("🚀 STARTING FULL STDP TRAINING SUITE ACROSS ALL 6 NUMBER SYSTEMS")
    print(f"   Selected Models: {', '.join([m.upper() for m in modes])}")
    print("=" * 70)

    for i, mode in enumerate(modes, 1):
        print(f"\n>>> [{i}/{len(modes)}] Processing Number System: {mode.upper()}")
        hist = train_single_stdp_model(
            canonical_mode=mode,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            save_dir=save_dir,
            **kw
        )
        results[mode] = hist

    # Print Comparative Summary Table
    print("\n" + "=" * 70)
    print("🏆 STDP MULTI-PRECISION BENCHMARK SUMMARY TABLE")
    print("=" * 70)
    print(f"{'Number System':<25} | {'Bits':<6} | {'Test Acc (%)':<14} | {'Test Macro-F1':<15} | {'Epoch':<7}")
    print("-" * 70)
    for mode in modes:
        spec = MODES_CATALOG[mode]
        h = results[mode]
        print(
            f"{spec['display_name']:<25} | "
            f"{spec['precision_bits']:<6} | "
            f"{h.get('test_acc', 0.0):<14.2f} | "
            f"{h.get('test_f1', 0.0):<15.4f} | "
            f"{h['best_epoch']:<7}"
        )
    print("=" * 70 + "\n")
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="STDP Training Suite for ECG SNN")
    parser.add_argument('--mode', type=str, default='all', help="Number system mode ('all', 'fp32', 'fix16', 'posit8_es0', etc.)")
    parser.add_argument('--epochs', type=int, default=100, help="Max epochs per model")
    parser.add_argument('--batch-size', type=int, default=256, help="Batch size")
    parser.add_argument('--lr', type=float, default=4e-5, help="STDP learning rate")
    parser.add_argument('--save-dir', type=str, default='models/stdp', help="Directory to save STDP checkpoints")
    parser.add_argument('--init-from-sgbp', action='store_true', help="Warm-start from models/snn_<mode>.pt (report as SGBP+STDP fine-tuning)")
    parser.add_argument('--rr', action='store_true', help="Append RR-interval features (must match the SGBP model if warm-starting)")
    args = parser.parse_args()
    kw = dict(init_from_sgbp=args.init_from_sgbp, use_rr=args.rr)

    norm_mode = normalize_mode(args.mode)
    if norm_mode == 'all':
        train_all_stdp_models(ALL_CANONICAL_MODES, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, save_dir=args.save_dir, **kw)
    elif norm_mode == 'remaining':
        os.makedirs(args.save_dir, exist_ok=True)
        rem_modes = [m for m in ALL_CANONICAL_MODES if not os.path.exists(os.path.join(args.save_dir, f"snn_stdp_{m}.pt"))]
        if not rem_modes:
            print("All STDP models already have checkpoints! Use --mode <name> to re-train.")
        else:
            train_all_stdp_models(rem_modes, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, save_dir=args.save_dir, **kw)
    elif norm_mode in ALL_CANONICAL_MODES:
        train_single_stdp_model(canonical_mode=norm_mode, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, save_dir=args.save_dir, **kw)
    else:
        raise ValueError(f"Unknown mode: {args.mode}. Options: {ALL_CANONICAL_MODES + ['all', 'remaining']}")
