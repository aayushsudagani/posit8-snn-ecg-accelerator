"""
train.py — Master Training & Inference Engine for FC-SNN (All 6 Number Systems)
=============================================================================
Implements:
1. Unified training for all 6 number systems:
   - FP32: Standard 32-bit Floating Point baseline
   - Fixed-Point 16: Signed 16-bit Fixed-Point (Q4.12 / Q8.8)
   - Posit 8-bit (es=0): Tapered 8-bit posit with 0 exponent bits
   - Posit 8-bit (es=1): Tapered 8-bit posit with 1 exponent bit
   - Posit 8-bit (es=2): Tapered 8-bit posit with 2 exponent bits
   - BF16: 16-bit Brain Floating-Point format
   - 'all': Trains all 6 configurations sequentially and prints a comparative summary!
2. Surrogate Gradient BPTT training loop with Adam optimizer.
3. Cross-Entropy loss on accumulated output spike counts.
4. Early stopping / LR schedule / checkpoint selection on a PATIENT-LEVEL
   VALIDATION split of DS1 (macro-F1 over N,S,V,F). DS2 is only used once,
   at the end, for the reported test metrics (no test-set leakage).
5. Spike Rate Monitor logging firing rates per layer, alerting if < 1% or > 90%.
6. Flexible CLI with alias resolution (e.g. 'fixedpoint16', 'posit 8,0', 'bf16').
"""

try:  # Windows consoles default to cp1252; avoid UnicodeEncodeError on emoji/log output
    import sys as _sys
    _sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    _sys.stderr.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

import os
import time
import argparse
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from data_loader import get_data_loaders, input_dim_for
from metrics import aami_metrics, format_metrics
from spike_encoder import make_encoder
from fc_snn import FCSNN


# ---------------------------------------------------------------------------
# Number System Catalog & Aliases
# ---------------------------------------------------------------------------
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
    """
    Normalizes user input string into canonical mode key ('fp32', 'fix16', etc.), 'all', or 'remaining'.
    """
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

    valid_options = list(MODES_CATALOG.keys()) + ['all', 'remaining']
    raise ValueError(f"Unknown mode '{raw_mode}'. Valid choices are: {valid_options} or common aliases.")


def set_seed(seed: int = 42):
    """Fixes all random seeds for complete reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def spike_logits(spike_counts: torch.Tensor, logit_scale: float) -> torch.Tensor:
    """
    Logits for Cross-Entropy. The old code used spike_counts / T, which is bounded
    in [0, 1]: the softmax is then almost uniform and the CE gradient is tiny.
    Using the raw counts (logit_scale = 1.0, range 0..T) gives a usable margin.
    """
    return spike_counts * logit_scale


def train_epoch(model, encoder, train_loader, optimizer, criterion, device, timesteps, logit_scale=1.0, input_dropout=0.0):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    total_spikes_h1 = 0.0
    total_spikes_h2 = 0.0
    total_spikes_out = 0.0
    last_batch_size = 0

    num_batches = len(train_loader)
    for batch_idx, (data, targets) in enumerate(train_loader):
        data, targets = data.to(device), targets.to(device)
        optimizer.zero_grad()

        # Encode ECG windows into spike trains (timesteps, batch, features)
        spikes_in = encoder(data)
        if input_dropout > 0:
            # Regularisation only during training (randomly drop input spikes);
            # inference / hardware are unchanged.
            spikes_in = spikes_in * (torch.rand_like(spikes_in) >= input_dropout).float()

        # Record states only on last batch for spike rate health monitoring
        record_this = (batch_idx == num_batches - 1)
        spike_counts, states = model(spikes_in, record_states=record_this)

        loss = criterion(spike_logits(spike_counts, logit_scale), targets)

        # Surrogate gradient backprop
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(targets)
        preds = torch.argmax(spike_counts, dim=1)
        correct += (preds == targets).sum().item()
        total += len(targets)

        if record_this and states is not None:
            total_spikes_h1 = states['spikes_h1_count']
            total_spikes_h2 = states['spikes_h2_count']
            total_spikes_out = spike_counts.sum().item()
            last_batch_size = data.size(0)

    avg_loss = total_loss / total
    accuracy = 100.0 * correct / total

    # Firing rate calculation on representative sample (last batch)
    b = max(last_batch_size, 1)
    rate_h1 = 100.0 * total_spikes_h1 / (model.hidden1_dim * timesteps * b)
    rate_h2 = 100.0 * total_spikes_h2 / (model.hidden2_dim * timesteps * b)
    rate_out = 100.0 * total_spikes_out / (model.output_dim * timesteps * b)

    return avg_loss, accuracy, (rate_h1, rate_h2, rate_out)


def evaluate(model, encoder, loader, criterion, device, timesteps, logit_scale=1.0):
    """Returns (avg_loss, aami_metrics_dict, preds, targets)."""
    model.eval()
    total_loss = 0.0
    total = 0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for data, targets in loader:
            data, targets = data.to(device), targets.to(device)
            spikes_in = encoder(data)
            spike_counts, _ = model(spikes_in, record_states=False)

            loss = criterion(spike_logits(spike_counts, logit_scale), targets)
            total_loss += loss.item() * len(targets)
            total += len(targets)

            preds = torch.argmax(spike_counts, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())

    preds_arr, targets_arr = np.array(all_preds), np.array(all_targets)
    return total_loss / total, aami_metrics(targets_arr, preds_arr), preds_arr, targets_arr


def check_spike_health(rate_h1, rate_h2, rate_out, epoch):
    """Logs firing rates and alerts if rates indicate silent or exploding neurons."""
    for name, r in [('FC1', rate_h1), ('FC2', rate_h2), ('Output', rate_out)]:
        if r < 1.0:
            print(f"  WARNING [Epoch {epoch}]: {name} firing rate is very low ({r:.2f}% < 1%) - risk of dying neurons.")
        elif r > 90.0:
            print(f"  WARNING [Epoch {epoch}]: {name} firing rate is exploding ({r:.2f}% > 90%) - risk of saturation.")


def train_single_model(
    canonical_mode: str,
    epochs: int = 100,
    batch_size: int = 256,
    lr: float = 1e-3,
    timesteps: int = 25,
    patience: int = 10,
    frac_bits: int = 12,
    save_dir: str = 'models',
    device: str = None,
    use_rr: bool = False,
    logit_scale: float = 1.0,
    balance_power: float = 1.0,
    val_records=None,
    encoder_name: str = 'hw_rate',
    init_from: str = None,
    weight_decay: float = 0.0,
    input_dropout: float = 0.0,
):
    """
    Trains a single model given its canonical mode name.

    init_from: optional checkpoint (normally the FP32 model) to start from.
               This is quantization-aware fine-tuning (QAT): use a smaller lr.

    Model selection (early stopping, LR schedule, best checkpoint) uses ONLY the
    patient-level validation split of DS1. DS2 is evaluated once at the end.
    """
    spec = MODES_CATALOG[canonical_mode]
    es = spec['default_es']
    display_name = spec['display_name']

    set_seed(42)
    os.makedirs(save_dir, exist_ok=True)

    if device is None:
        # On Apple Silicon / small GPUs the CPU is often faster for sequential LIF loops
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print(f"\n========================================================", flush=True)
    print(f"Training Model: {display_name.upper()}", flush=True)
    print(f"   Canonical: {canonical_mode} | Device: {device} | Timesteps: {timesteps} | ES: {es} | RR features: {use_rr}", flush=True)
    print(f"========================================================", flush=True)

    train_loader, val_loader, test_loader, _ = get_data_loaders(
        batch_size=batch_size, balanced_sampling=True, use_rr=use_rr,
        val_records=val_records, balance_power=balance_power)
    in_dim = input_dim_for(use_rr)

    encoder = make_encoder(encoder_name, timesteps).to(device)
    model = FCSNN(
        input_dim=in_dim,
        hidden1_dim=256,
        hidden2_dim=128,
        output_dim=5,
        beta=0.9,
        threshold=1.0,
        mode=canonical_mode,
        es=es,
        frac_bits=frac_bits
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    best_val_f1 = -1.0
    if init_from:
        init_ckpt = torch.load(init_from, map_location=device)
        model.load_state_dict(init_ckpt['state_dict'])
        print(f"  QAT warm start from {init_from} (lr={lr})")
        # Post-training-quantization score on validation = the bar QAT must beat
        _, ptq_m, _, _ = evaluate(model, encoder, val_loader, criterion, device, timesteps, logit_scale)
        print(f"  Zero-shot PTQ on validation: Macro-F1 {ptq_m['macro_f1']:.4f}")

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=4)

    best_val_acc = 0.0
    best_epoch = 0
    patience_counter = 0
    checkpoint_path = os.path.join(save_dir, f"snn_{canonical_mode}.pt")

    def make_payload(epoch, val_loss, val_acc, val_f1):
        return {
            'epoch': epoch,
            'mode': canonical_mode,
            'model_state_dict': model.state_dict(),
            'state_dict': model.state_dict(),
            'val_loss': val_loss,
            'val_acc': val_acc,
            'val_f1': val_f1,
            'selection': 'val_macro_f1_NSVF',
            'history': history,
            'es': es,
            'frac_bits': frac_bits,
            'timesteps': timesteps,
            'use_rr': use_rr,
            'input_dim': in_dim,
            'logit_scale': logit_scale,
            'val_records': list(val_records) if val_records else None,
            'encoder': encoder_name,
            'init_from': init_from,
            'hparams': {'lr': lr, 'batch_size': batch_size, 'weight_decay': weight_decay,
                        'input_dropout': input_dropout, 'balance_power': balance_power},
        }

    checkpoint_path = os.path.join(save_dir, f"snn_{canonical_mode}.pt")
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': [], 'val_f1': [],
        'rates': [],
        'best_val_acc': 0.0,
        'best_val_f1': 0.0,
        'best_epoch': 0,
        'train_time': 0.0
    }

    start_time = time.time()

    if init_from:
        # Keep the zero-shot PTQ model unless a QAT epoch beats it on validation
        best_val_f1 = ptq_m['macro_f1']
        torch.save(make_payload(0, float('nan'), 100.0 * ptq_m['accuracy'], best_val_f1), checkpoint_path)

    for epoch in range(1, epochs + 1):
        ep_start = time.time()
        tr_loss, tr_acc, rates = train_epoch(model, encoder, train_loader, optimizer, criterion, device, timesteps, logit_scale, input_dropout)
        val_loss, val_m, _, _ = evaluate(model, encoder, val_loader, criterion, device, timesteps, logit_scale)
        val_acc, val_f1 = 100.0 * val_m['accuracy'], val_m['macro_f1']
        scheduler.step(val_f1)

        ep_time = time.time() - ep_start
        history['train_loss'].append(tr_loss)
        history['train_acc'].append(tr_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['val_f1'].append(val_f1)
        history['rates'].append(rates)

        pc = val_m['per_class']
        print(
            f"Epoch {epoch:02d}/{epochs:02d} [{ep_time:.1f}s] | "
            f"Train Loss: {tr_loss:.4f}, Acc: {tr_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.2f}%, Macro-F1: {val_f1:.4f} "
            f"(Se S/V/F: {pc['S']['Se']*100:.0f}/{pc['V']['Se']*100:.0f}/{pc['F']['Se']*100:.0f}%) | "
            f"Firing: [H1 {rates[0]:.1f}%, H2 {rates[1]:.1f}%, Out {rates[2]:.1f}%]",
            flush=True
        )
        check_spike_health(rates[0], rates[1], rates[2], epoch)

        # Model selection on VALIDATION macro-F1 (never on the test set)
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_val_acc = val_acc
            best_epoch = epoch
            patience_counter = 0

            save_payload = make_payload(epoch, val_loss, val_acc, val_f1)
            torch.save(save_payload, checkpoint_path)
            print(f"  Saved Best Checkpoint -> {checkpoint_path} (Val Macro-F1: {val_f1:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\n[Early Stopping] No improvement in validation macro-F1 for {patience} epochs.")
                break

    total_time = time.time() - start_time
    history['best_val_acc'] = best_val_acc
    history['best_val_f1'] = best_val_f1
    history['best_epoch'] = best_epoch
    history['train_time'] = total_time

    # ---- Final, one-time evaluation of the selected checkpoint on DS2 ----
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt['state_dict'])
    _, test_m, _, _ = evaluate(model, encoder, test_loader, criterion, device, timesteps, logit_scale)
    print(format_metrics(test_m, title=f"\nFINAL TEST (DS2) — {display_name} (selected epoch {best_epoch} by val macro-F1)"))
    ckpt['test_metrics'] = {k: v for k, v in test_m.items() if k != 'confusion_matrix'}
    ckpt['test_acc'] = 100.0 * test_m['accuracy']
    ckpt['test_f1'] = test_m['macro_f1']
    torch.save(ckpt, checkpoint_path)

    history['test_acc'] = 100.0 * test_m['accuracy']
    history['test_f1'] = test_m['macro_f1']

    print(f"\nFinished Training {display_name} in {total_time/60.0:.2f} min. "
          f"Best Val Macro-F1: {best_val_f1:.4f} at Epoch {best_epoch} | Test Macro-F1: {test_m['macro_f1']:.4f}")
    return checkpoint_path, history


def train_all_models(
    epochs: int = 100,
    batch_size: int = 256,
    lr: float = 1e-3,
    timesteps: int = 25,
    patience: int = 10,
    frac_bits: int = 12,
    save_dir: str = 'models',
    device: str = None,
    skip_existing: bool = False,
    only_remaining: bool = False,
    **train_kwargs
):
    """
    Trains all (or remaining) number systems sequentially and prints a comparative summary table.
    """
    header_title = "TRAINING REMAINING NUMBER SYSTEMS (SKIPPING POSIT8_ES1)" if only_remaining else "BATCH TRAINING ALL 6 NUMBER SYSTEMS"
    print("\n" + "="*80)
    print(f"🚀 {header_title}")
    print("   1. FP32 (Floating-Point 32-bit)")
    print("   2. Fixed-Point 16-bit (Fix16 Q4.12)")
    print("   3. Posit 8-bit (es=0)")
    print("   4. Posit 8-bit (es=1) [Flagship]")
    print("   5. Posit 8-bit (es=2)")
    print("   6. Brain Floating-Point 16-bit (BF16)")
    print("="*80, flush=True)

    start_all = time.time()
    results = []

    for idx, mode_key in enumerate(ALL_CANONICAL_MODES, 1):
        spec = MODES_CATALOG[mode_key]
        ckpt_path = os.path.join(save_dir, f"snn_{mode_key}.pt")

        should_skip = False
        if only_remaining and mode_key == 'posit8_es1' and os.path.exists(ckpt_path):
            should_skip = True
        elif skip_existing and os.path.exists(ckpt_path):
            should_skip = True

        if should_skip:
            try:
                saved_ckpt = torch.load(ckpt_path, map_location='cpu')
                v_acc = saved_ckpt.get('test_acc', saved_ckpt.get('val_acc', 0.0))
                v_f1 = saved_ckpt.get('test_f1', saved_ckpt.get('val_f1', 0.0))
                b_ep = saved_ckpt.get('epoch', 'N/A')
            except Exception:
                v_acc = 0.0
                v_f1 = 0.0
                b_ep = 'N/A'

            print(f"\n>>> [{idx}/6] [SKIPPING ALREADY TRAINED] {spec['display_name']}")
            results.append({
                'name': spec['display_name'],
                'precision': f"{spec['precision_bits']}-bit",
                'accuracy': v_acc,
                'f1': v_f1,
                'best_epoch': b_ep,
                'time_min': 0.0,
                'checkpoint': ckpt_path
            })
            continue

        print(f"\n>>> [{idx}/6] Starting {spec['display_name']}...")
        ckpt_path, hist = train_single_model(
            canonical_mode=mode_key,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            timesteps=timesteps,
            patience=patience,
            frac_bits=frac_bits,
            save_dir=save_dir,
            device=device,
            **train_kwargs
        )
        results.append({
            'name': spec['display_name'],
            'precision': f"{spec['precision_bits']}-bit",
            'accuracy': hist.get('test_acc', 0.0),
            'f1': hist.get('test_f1', 0.0),
            'best_epoch': hist['best_epoch'],
            'time_min': hist['train_time'] / 60.0,
            'checkpoint': ckpt_path
        })

    total_all_time = time.time() - start_all

    # Print Summary Table
    print("\n" + "="*88)
    print("🏆 ALL 6 MODELS SUMMARY (INCLUDING REMAINING / PREVIOUSLY TRAINED)")
    print("="*88)
    print(f"{'Number System':<36} | {'Precision':<10} | {'Test Acc':<9} | {'Test F1':<8} | {'Epoch':<6} | {'Time (m)':<8} | {'Checkpoint'}")
    print("-" * 88)
    for r in results:
        print(f"{r['name']:<36} | {r['precision']:<10} | {r['accuracy']:>7.2f}% | {r['f1']:.4f} | {str(r['best_epoch']):>5} | {r['time_min']:>8.2f} | {r['checkpoint']}")
    print("="*88)
    print(f"Total Session Time: {total_all_time/60.0:.2f} minutes.\n")

    return results


def train_model(
    mode: str = 'all',
    epochs: int = 100,
    batch_size: int = 256,
    lr: float = 1e-3,
    timesteps: int = 25,
    patience: int = 10,
    es: int = 1,
    frac_bits: int = 12,
    save_dir: str = 'models',
    device: str = None,
    skip_existing: bool = False,
    **train_kwargs
):
    """
    Unified entry point. Accepts any mode name, alias, 'remaining', or 'all'.
    Note: es is determined by the mode name (posit8_es0/1/2); the `es` argument is ignored.
    """
    canonical_mode = normalize_mode(mode)

    if canonical_mode in ['all', 'remaining']:
        return train_all_models(
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            timesteps=timesteps,
            patience=patience,
            frac_bits=frac_bits,
            save_dir=save_dir,
            device=device,
            skip_existing=skip_existing,
            only_remaining=(canonical_mode == 'remaining'),
            **train_kwargs
        )
    else:
        return train_single_model(
            canonical_mode=canonical_mode,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            timesteps=timesteps,
            patience=patience,
            frac_bits=frac_bits,
            save_dir=save_dir,
            device=device,
            **train_kwargs
        )


# ---------------------------------------------------------------------------
# CLI Argument Parser
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Train FC-SNN across all 6 number systems: FP32, Fix16, Posit(8,0), Posit(8,1), Posit(8,2), BF16 (or 'remaining'/'all')"
    )
    parser.add_argument(
        '--mode',
        type=str,
        default='all',
        help="Model type to train: 'all' (default), 'remaining' (skips already-trained Posit-8), 'fp32', 'fix16', 'posit8_0', 'posit8_1', 'posit8_2', 'bf16'"
    )
    parser.add_argument('--epochs', type=int, default=100, help="Number of training epochs (default: 100)")
    parser.add_argument('--batch-size', type=int, default=256, help="Batch size (default: 256)")
    parser.add_argument('--lr', type=float, default=1e-3, help="Learning rate (default: 1e-3)")
    parser.add_argument('--timesteps', type=int, default=25, help="SNN timesteps (default: 25)")
    parser.add_argument('--patience', type=int, default=10, help="Early stopping patience (default: 10)")
    parser.add_argument('--es', type=int, default=1, help="(ignored) es is taken from the mode name, e.g. posit8_es2")
    parser.add_argument('--rr', action='store_true', help="Append thermometer-coded RR-interval features (+40 inputs; strongly recommended for class S)")
    parser.add_argument('--logit-scale', type=float, default=1.0, help="CE logits = spike_counts * scale (default 1.0 = raw counts)")
    parser.add_argument('--balance-power', type=float, default=1.0, help="Class-balanced sampling strength: 1.0 = full (default), 0.5 = sqrt, 0 = none")
    parser.add_argument('--encoder', type=str, default='hw_rate', choices=['hw_rate', 'float_rate'],
                        help="hw_rate = integer 8-bit rate encoder that the RTL reproduces exactly (default)")
    parser.add_argument('--init-from', type=str, default=None,
                        help="Checkpoint to warm-start from (QAT fine-tuning, e.g. models/snn_fp32.pt; use --lr 2e-4)")
    parser.add_argument('--weight-decay', type=float, default=0.0, help="AdamW weight decay")
    parser.add_argument('--input-dropout', type=float, default=0.0, help="Drop this fraction of input spikes during training (regularisation)")
    parser.add_argument('--save-dir', type=str, default='models', help="Where to save checkpoints (e.g. models_rr for RR runs)")
    parser.add_argument('--val-records', type=str, default=None, help="Comma-separated DS1 record ids for validation (default: data_loader.VAL_RECORDS)")
    parser.add_argument('--frac-bits', type=int, default=12, help="Fractional bits for Fix16 (default: 12)")
    parser.add_argument('--skip-existing', action='store_true', help="Skip retraining for any model checkpoint that already exists")
    parser.add_argument('--device', type=str, default=None, choices=['cpu', 'mps', 'cuda'], help="Execution device (default: cpu)")
    args = parser.parse_args()

    train_model(
        mode=args.mode,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        timesteps=args.timesteps,
        patience=args.patience,
        es=args.es,
        frac_bits=args.frac_bits,
        device=args.device,
        save_dir=args.save_dir,
        skip_existing=args.skip_existing,
        use_rr=args.rr,
        encoder_name=args.encoder,
        init_from=args.init_from,
        weight_decay=args.weight_decay,
        input_dropout=args.input_dropout,
        logit_scale=args.logit_scale,
        balance_power=args.balance_power,
        val_records=args.val_records.split(',') if args.val_records else None,
    )
