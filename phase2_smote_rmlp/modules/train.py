"""
train.py — Spiking rMLP Training with Chu 2022 Sparsity Regularization & QAT
============================================================================
Implements:
1. Cross-Entropy Classification Loss + Hardware-Aware Sparsity Regularization:
     Total Loss = Loss_CE + SPARSITY_LAMBDA * (avg_spike_rate - TARGET_RATE)^2
2. Decoupled Training Pipeline:
     - Stage 1: Full FP32 rMLP baseline training with SMOTE & Sparsity penalty.
     - Stage 2: Quantization-Aware Fine-Tuning (QAT) starting from pre-trained FP32 weights.
3. Model selection (checkpoint, early stopping) on the patient-level VALIDATION
   split using macro-F1 over N,S,V,F. The DS2 test set is evaluated once at the
   end of each stage and never used for any decision (no test-set leakage).
"""

import os
import sys
import time
from pathlib import Path
root = Path(__file__).resolve().parent.parent
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

import numpy as np
import torch
import torch.nn as nn

try:
    from modules.fc_snn import SpikingRMLP
    from modules.spike_encoder import DeltaModulationEncoder
    from modules.metrics import aami_metrics, format_metrics
    import config
except ImportError:
    from fc_snn import SpikingRMLP
    from spike_encoder import DeltaModulationEncoder
    from metrics import aami_metrics, format_metrics
    import config


MODE_ES = {'posit8_es0': 0, 'posit8_es1': 1, 'posit8_es2': 2}


def build_model(mode: str, input_dim: int, device: str):
    es = MODE_ES.get(mode, 1)
    model = SpikingRMLP(
        input_dim=input_dim,
        hidden1_dim=config.HIDDEN1_DIM,
        hidden2_dim=config.HIDDEN2_DIM,
        output_dim=config.OUTPUT_DIM,
        beta=config.BETA,
        threshold=config.THRESHOLD,
        mode=mode,
        es=es
    ).to(device)
    model.set_mode(mode, es=es)
    return model, es


def train_epoch(
    model: SpikingRMLP,
    encoder: DeltaModulationEncoder,
    train_loader,
    optimizer,
    criterion,
    device: str,
    sparsity_lambda: float = config.SPARSITY_LAMBDA,
    target_rate: float = config.TARGET_RATE,
    logit_scale: float = config.LOGIT_SCALE,
):
    """Trains for one epoch using Cross-Entropy + Sparsity Regularization."""
    model.train()
    total_loss = total_ce_loss = total_sp_loss = 0.0
    correct = total = 0
    rates_h1, rates_h2, rates_out = [], [], []

    for data, targets in train_loader:
        data, targets = data.to(device), targets.to(device)
        optimizer.zero_grad()

        spikes_in = encoder(data)
        spike_counts, states = model(spikes_in, record_states=False)

        # Logits = raw spike counts * scale (counts / T was bounded in [0, 1])
        loss_ce = criterion(spike_counts * logit_scale, targets)
        loss_sparsity = (states['avg_spike_rate'] - target_rate) ** 2
        total_batch_loss = loss_ce + sparsity_lambda * loss_sparsity

        total_batch_loss.backward()
        optimizer.step()

        b = len(targets)
        total_loss += total_batch_loss.item() * b
        total_ce_loss += loss_ce.item() * b
        total_sp_loss += loss_sparsity.item() * b
        correct += (torch.argmax(spike_counts, dim=1) == targets).sum().item()
        total += b
        rates_h1.append(states['rate_h1'])
        rates_h2.append(states['rate_h2'])
        rates_out.append(states['rate_out'])

    return (total_loss / total, total_ce_loss / total, total_sp_loss / total, 100.0 * correct / total,
            (float(np.mean(rates_h1)), float(np.mean(rates_h2)), float(np.mean(rates_out))))


def evaluate(model, encoder, loader, criterion, device: str, logit_scale: float = config.LOGIT_SCALE):
    """Returns (avg_loss, aami_metrics dict, (rate_h1, rate_h2, rate_out))."""
    model.eval()
    total_loss = 0.0
    total = 0
    all_preds, all_targets = [], []
    rates_h1, rates_h2, rates_out = [], [], []

    with torch.no_grad():
        for data, targets in loader:
            data, targets = data.to(device), targets.to(device)
            spike_counts, states = model(encoder(data), record_states=False)
            total_loss += criterion(spike_counts * logit_scale, targets).item() * len(targets)
            total += len(targets)
            all_preds.extend(torch.argmax(spike_counts, dim=1).cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            rates_h1.append(states['rate_h1'])
            rates_h2.append(states['rate_h2'])
            rates_out.append(states['rate_out'])

    m = aami_metrics(np.array(all_targets), np.array(all_preds))
    return total_loss / total, m, (float(np.mean(rates_h1)), float(np.mean(rates_h2)), float(np.mean(rates_out)))


def _final_test(model, encoder, test_loader, criterion, device, save_path, title):
    """Loads the selected checkpoint, evaluates it ONCE on DS2 and stores the result."""
    ckpt = torch.load(save_path, map_location=device)
    model.load_state_dict(ckpt['state_dict'])
    _, m, _ = evaluate(model, encoder, test_loader, criterion, device)
    print(format_metrics(m, title=title))
    ckpt['test_acc'] = 100.0 * m['accuracy']
    ckpt['test_f1'] = m['macro_f1']
    ckpt['test_metrics'] = {k: v for k, v in m.items() if k != 'confusion_matrix'}
    torch.save(ckpt, save_path)
    return m


def _run_training(model, encoder, train_loader, val_loader, optimizer, scheduler, criterion, device,
                  epochs, save_path, payload_extra, sparsity_lambda, no_early_stop, min_epochs, label,
                  init_val_f1=-1.0):
    best_val_f1 = init_val_f1
    best_epoch = 0
    patience_counter = 0
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'val_f1': []}

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr_loss, tr_ce, tr_sp, tr_acc, tr_rates = train_epoch(
            model, encoder, train_loader, optimizer, criterion, device, sparsity_lambda=sparsity_lambda)
        val_loss, val_m, _ = evaluate(model, encoder, val_loader, criterion, device)
        scheduler.step()
        val_acc, val_f1 = 100.0 * val_m['accuracy'], val_m['macro_f1']

        history['train_loss'].append(tr_loss)
        history['train_acc'].append(tr_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['val_f1'].append(val_f1)

        pc = val_m['per_class']
        print(
            f"  {label} Epoch {epoch:02d}/{epochs:02d} [{time.time() - t0:.1f}s] | "
            f"Train Loss: {tr_loss:.4f} (CE {tr_ce:.4f}, Sp {tr_sp:.6f}) Acc {tr_acc:.2f}% | "
            f"Val Acc {val_acc:.2f}% Macro-F1 {val_f1:.4f} (Se S/V/F {pc['S']['Se']*100:.0f}/{pc['V']['Se']*100:.0f}/{pc['F']['Se']*100:.0f}%) | "
            f"Spikes H1 {tr_rates[0]*100:.1f}% H2 {tr_rates[1]*100:.1f}%"
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            patience_counter = 0
            payload = {'epoch': epoch, 'state_dict': model.state_dict(), 'val_acc': val_acc, 'val_f1': val_f1,
                       'selection': 'val_macro_f1_NSVF', 'history': history}
            payload.update(payload_extra)
            torch.save(payload, save_path)
            print(f"  Saved best {label} checkpoint -> {save_path} (Val Macro-F1 {val_f1:.4f})")
        else:
            patience_counter += 1
            if not no_early_stop and patience_counter >= config.PATIENCE and epoch >= min_epochs:
                print(f"  Early stopping: no val macro-F1 improvement for {config.PATIENCE} epochs.")
                break
    return best_val_f1, best_epoch


def train_fp32_baseline(
    train_loader,
    val_loader,
    test_loader,
    epochs: int = config.FP32_EPOCHS,
    lr: float = config.LR_FP32,
    device: str = 'cpu',
    save_path: str = str(config.MODELS_DIR / 'rmlp_fp32.pt'),
    input_dim: int = config.INPUT_DIM,
    use_rr: bool = False,
    no_early_stop: bool = False,
    **kwargs
):
    """Trains the FP32 rMLP baseline; selects on validation, reports test once."""
    print("\n========================================================")
    print(f"STAGE 1: Training FP32 Spiking rMLP Baseline ({epochs} Epochs)")
    print(f"   Architecture: {input_dim} -> 256 (Recurrent) -> 128 (Recurrent) -> 5")
    print(f"   Sparsity Lambda: {config.SPARSITY_LAMBDA} | Target Spike Rate: {config.TARGET_RATE*100:.1f}%")
    print("========================================================")

    encoder = DeltaModulationEncoder(timesteps=config.TIMESTEPS, threshold=config.DELTA_THRESHOLD).to(device)
    model, _ = build_model('fp32', input_dim, device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=config.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    extra = {'mode': 'fp32', 'es': 1, 'use_rr': use_rr, 'input_dim': input_dim,
             'config': {'hidden1_dim': config.HIDDEN1_DIM, 'hidden2_dim': config.HIDDEN2_DIM,
                        'output_dim': config.OUTPUT_DIM, 'beta': config.BETA,
                        'threshold': config.THRESHOLD, 'timesteps': config.TIMESTEPS}}
    best_f1, best_epoch = _run_training(model, encoder, train_loader, val_loader, optimizer, scheduler, criterion,
                                        device, epochs, save_path, extra, config.SPARSITY_LAMBDA,
                                        no_early_stop, min_epochs=40, label='FP32')
    print(f"\nFP32 baseline done. Best Val Macro-F1 {best_f1:.4f} (epoch {best_epoch})")
    _final_test(model, encoder, test_loader, criterion, device, save_path, "\nFINAL TEST (DS2) — FP32 rMLP")
    return model, encoder, best_f1


def finetune_quantized_model(
    mode: str,
    fp32_ckpt_path: str,
    train_loader,
    val_loader,
    test_loader,
    epochs: int = config.FINETUNE_EPOCHS,
    lr: float = None,
    device: str = 'cpu',
    save_dir: str = str(config.MODELS_DIR),
    input_dim: int = config.INPUT_DIM,
    use_rr: bool = False,
    from_scratch: bool = False,
    no_early_stop: bool = False,
    **kwargs
):
    """Quantization-Aware Fine-Tuning (QAT) from the FP32 weights (or from scratch)."""
    encoder = DeltaModulationEncoder(timesteps=config.TIMESTEPS, threshold=config.DELTA_THRESHOLD).to(device)
    criterion = nn.CrossEntropyLoss()
    model, es = build_model(mode, input_dim, device)

    if from_scratch or not os.path.exists(fp32_ckpt_path):
        print(f"\n========================================================")
        print(f"Training {mode.upper()} rMLP from scratch ({epochs} Epochs)")
        print(f"========================================================")
        init_f1 = -1.0
        from_scratch = True
    else:
        print(f"\n========================================================")
        print(f"QAT: FP32 weights -> {mode.upper()} ({epochs} Epochs)")
        print(f"========================================================")
        ckpt = torch.load(fp32_ckpt_path, map_location=device)
        model.load_state_dict(ckpt['state_dict'], strict=True)
        model.set_mode(mode, es=es)
        # Zero-shot (post-training quantization) score, measured on VALIDATION
        _, zs_m, _ = evaluate(model, encoder, val_loader, criterion, device)
        init_f1 = zs_m['macro_f1']
        print(f"  Zero-shot PTQ on validation: Acc {zs_m['accuracy']*100:.2f}% | Macro-F1 {init_f1:.4f}")

    eff_lr = lr if lr is not None else (config.LR_FP32 if from_scratch else config.LR_FINETUNE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=eff_lr, weight_decay=config.WEIGHT_DECAY * 0.5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    save_path = os.path.join(save_dir, f"rmlp_{mode}.pt")
    extra = {'mode': mode, 'es': es, 'use_rr': use_rr, 'input_dim': input_dim, 'from_scratch': from_scratch}

    if not from_scratch:
        # Save the zero-shot model first, so it is kept if no QAT epoch beats it
        torch.save({'epoch': 0, 'state_dict': model.state_dict(), 'val_f1': init_f1,
                    'selection': 'val_macro_f1_NSVF', **extra}, save_path)

    best_f1, best_epoch = _run_training(model, encoder, train_loader, val_loader, optimizer, scheduler, criterion,
                                        device, epochs, save_path, extra, config.SPARSITY_LAMBDA * 0.5,
                                        no_early_stop, min_epochs=35, label=mode.upper(), init_val_f1=init_f1)
    print(f"{mode.upper()} done. Best Val Macro-F1 {best_f1:.4f} (epoch {best_epoch}; 0 = zero-shot PTQ)")
    _final_test(model, encoder, test_loader, criterion, device, save_path, f"\nFINAL TEST (DS2) — {mode.upper()} rMLP")
    return model, best_f1


if __name__ == '__main__':
    print("Testing train.py loss function & quick train step...")
    model = SpikingRMLP(mode='fp32')
    encoder = DeltaModulationEncoder()
    dummy_x = torch.rand(4, 250)
    dummy_y = torch.tensor([0, 1, 2, 3])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    counts, states = model(encoder(dummy_x))
    loss = criterion(counts * config.LOGIT_SCALE, dummy_y) + config.SPARSITY_LAMBDA * (states['avg_spike_rate'] - config.TARGET_RATE) ** 2
    loss.backward()
    optimizer.step()
    print(f"Loss: {loss.item():.4f} — train step OK")
