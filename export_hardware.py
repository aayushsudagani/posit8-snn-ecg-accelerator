"""
export_hardware.py — Freeze the final model and export everything the RTL needs
================================================================================
Inputs : a trained posit8 checkpoint (phase-1 FC-SNN, normally with --rr)
Outputs (in --out-dir, default hardware/fcsnn_posit8):
  frozen_model.pt        frozen copy of the checkpoint (+ SHA-256 in model_card.json)
  w1_posit8.hex ...      weights as posit8 bytes, row-major [out][in], one byte per line
  w*_posit8.coe          same, Vivado BRAM init format
  params.vh              Verilog parameters (ES, BETA code, sizes, T, N_BEATS)
  stim_u.hex             N_BEATS x N_IN 8-bit input codes (real DS2 test beats)
  golden.txt             per beat: 5 spike counts, predicted class, true label
  golden_trace_beat0.txt per-timestep spikes/membranes of every layer for beat 0
  unit_decode_es*.txt / unit_round_es*.txt   vectors for tb_posit8_units.v
  model_card.json        metrics (PyTorch vs bit-exact integer model), hashes, settings

The golden reference comes from hw_model.py (integer, bit-exact). The script also
checks that hw_model and the PyTorch model agree on every DS2 test beat.
"""

import os
try:
    import sys as _sys
    _sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass
import json
import shutil
import hashlib
import argparse
from pathlib import Path

import numpy as np
import torch

from data_loader import load_splits, CLASS_NAMES, VAL_RECORDS
from hw_model import HwFCSNN, Posit8Int, features_to_u8, check_agreement
from metrics import aami_metrics, format_metrics
from quantization import posit8_to_bytes

ROOT = Path(__file__).resolve().parent


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def write_hex(arr, path):
    with open(path, 'w', encoding='utf-8') as f:
        for b in np.asarray(arr, dtype=np.uint8).ravel():
            f.write(f"{int(b):02x}\n")


def write_coe(arr, path):
    flat = np.asarray(arr, dtype=np.uint8).ravel()
    with open(path, 'w', encoding='utf-8') as f:
        f.write("memory_initialization_radix=16;\nmemory_initialization_vector=\n")
        f.write(",\n".join(f"{int(b):02x}" for b in flat) + ";\n")


def write_unit_vectors(out: Path):
    """Exhaustive decode table + rounding vectors (all exact ties) for tb_posit8_units.v."""
    rng = np.random.RandomState(0)
    for es in (0, 1, 2):
        p = Posit8Int(es)
        F = p.F
        with open(out / f'unit_decode_es{es}.txt', 'w', encoding='utf-8') as f:
            for c in range(256):
                f.write(f"{c} {int(p.dec[c]) if c != 0x80 else 0}\n")
        lines = []
        for sel, S in ((0, F), (1, 2 * F)):
            sv = [int(v) << (S - F) for v in p.sorted_vals]
            xs = []
            for a, b in zip(sv[:-1], sv[1:]):
                m2 = a + b
                xs += [m2 // 2 - 1, m2 // 2, m2 // 2 + 1]
            lim = min(2 * sv[-1], 2 ** 62)
            xs += [int(v) for v in rng.randint(-lim, lim, 2000, dtype=np.int64)]
            xs += [sv[-1] * 3, -sv[-1] * 3, 0, 1, -1]
            for x in xs:
                if abs(x) >= 2 ** 62:
                    continue
                arr = np.array([x], dtype=object) if p.big else np.array([x], dtype=np.int64)
                lines.append(f"{sel} {x} {int(p.round(arr, S)[0])}\n")
        with open(out / f'unit_round_es{es}.txt', 'w', encoding='utf-8') as f:
            f.writelines(lines)


def pick_beats(y: np.ndarray, per_class: int, seed: int = 0) -> np.ndarray:
    """A few test beats of every class (deterministic)."""
    rng = np.random.RandomState(seed)
    idx = []
    for c in range(5):
        cand = np.where(y == c)[0]
        if len(cand):
            idx += list(rng.choice(cand, min(per_class, len(cand)), replace=False))
    return np.array(sorted(idx))


def main():
    ap = argparse.ArgumentParser(description="Freeze model + export RTL weights and golden references")
    ap.add_argument('--ckpt', required=True, help="Final posit8 checkpoint (e.g. models_rr/snn_posit8_es1.pt)")
    ap.add_argument('--out-dir', default=str(ROOT / 'hardware' / 'fcsnn_posit8'))
    ap.add_argument('--per-class', type=int, default=8, help="Golden test beats per class")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(args.ckpt, map_location='cpu')
    mode = ckpt['mode']
    if not mode.startswith('posit8'):
        raise SystemExit(f"Checkpoint mode is {mode}; the accelerator implements posit8 only.")
    es = ckpt['es']
    use_rr = bool(ckpt.get('use_rr', False))
    if ckpt.get('encoder', 'float_rate') != 'hw_rate':
        raise SystemExit("Checkpoint was trained with the float encoder; retrain with --encoder hw_rate.")

    # 1. Freeze
    frozen = out / 'frozen_model.pt'
    shutil.copyfile(args.ckpt, frozen)
    print(f"Frozen model -> {frozen}")

    # 2. Weights
    hw = HwFCSNN.from_checkpoint(ckpt)
    dims = [hw.w_bytes[0].shape[1]] + [w.shape[0] for w in hw.w_bytes]
    for i, w in enumerate(hw.w_bytes, 1):
        write_hex(w, out / f'w{i}_posit8.hex')
        write_coe(w, out / f'w{i}_posit8.coe')
    print(f"Weights: {dims[0]}-{dims[1]}-{dims[2]}-{dims[3]}, {sum(w.size for w in hw.w_bytes):,} bytes, "
          f"beta code 0x{hw.beta_byte:02X}")

    # 3. Data
    splits = load_splits(use_rr=use_rr, verbose=False)
    X_test, y_test = splits['test']
    X_val, y_val = splits['val']

    # 4. Bit-exact integer model on the full test set + agreement with PyTorch
    print("Running bit-exact integer model on DS2 ...")
    preds = []
    for i in range(0, len(X_test), 4096):
        _, p, _ = hw.run(features_to_u8(X_test[i:i + 4096]))
        preds.append(p)
    hw_test = aami_metrics(y_test, np.concatenate(preds))
    print(format_metrics(hw_test, title="Integer (hardware) model on DS2 test set"))
    agree = check_agreement(args.ckpt, X_test)
    print(f"PyTorch vs integer model: predictions agree on {agree['pred_agreement']*100:.3f}% "
          f"and spike counts on {agree['count_agreement']*100:.3f}% of {agree['n']} test beats")

    # 5. Golden reference beats
    sel = pick_beats(y_test, args.per_class)
    u = features_to_u8(X_test[sel])
    counts, gpred, trace = hw.run(u, trace=True)
    write_hex(u, out / 'stim_u.hex')
    with open(out / 'golden.txt', 'w', encoding='utf-8') as f:
        for c, p, lab in zip(counts, gpred, y_test[sel]):
            f.write(" ".join(str(int(v)) for v in c) + f" {int(p)} {int(lab)}\n")
    with open(out / 'golden_index.txt', 'w', encoding='utf-8') as f:
        f.write("# row -> DS2 test index, true class\n")
        for r, (i, lab) in enumerate(zip(sel, y_test[sel])):
            f.write(f"{r} {int(i)} {CLASS_NAMES[int(lab)]}\n")

    def bits_hex(v):
        word = 0
        for k, b in enumerate(v):
            if b:
                word |= 1 << k
        return f"{word:0{(len(v) + 3) // 4}x}"

    with open(out / 'golden_trace_beat0.txt', 'w', encoding='utf-8') as f:
        f.write(f"# Beat 0 (DS2 index {int(sel[0])}, class {CLASS_NAMES[int(y_test[sel[0]])]})\n")
        f.write("# spike vectors: hex, bit k = neuron k ; membranes: posit8 bytes after the step\n")
        for t in range(hw.T):
            f.write(f"T={t:02d} s_in={bits_hex(trace['s_in'][t][0])}\n")
            f.write(f"      s1={bits_hex(trace['s1'][t][0])}\n")
            f.write(f"      s2={bits_hex(trace['s2'][t][0])}\n")
            f.write(f"      s3={bits_hex(trace['s3'][t][0])} v3={' '.join(f'{int(b):02x}' for b in trace['v3'][t][0])}\n")
            f.write(f"      v1={''.join(f'{int(b):02x}' for b in trace['v1'][t][0])}\n")
            f.write(f"      v2={''.join(f'{int(b):02x}' for b in trace['v2'][t][0])}\n")

    with open(out / 'params.vh', 'w', encoding='utf-8') as f:
        f.write("// Generated by export_hardware.py — do not edit\n")
        f.write(f"localparam ES = {es};\n")
        f.write(f"localparam [7:0] BETA = 8'h{hw.beta_byte:02X};\n")
        f.write(f"localparam N_IN = {dims[0]};\nlocalparam N_H1 = {dims[1]};\n")
        f.write(f"localparam N_H2 = {dims[2]};\nlocalparam N_OUT = {dims[3]};\n")
        f.write(f"localparam T = {hw.T};\nlocalparam N_BEATS = {len(sel)};\n")

    write_unit_vectors(out)

    # 6. Model card
    card = {
        'source_checkpoint': str(args.ckpt),
        'frozen_model_sha256': sha256(frozen),
        'mode': mode, 'es': es, 'use_rr': use_rr, 'encoder': ckpt.get('encoder'),
        'architecture': dims, 'timesteps': hw.T, 'beta': 0.9, 'beta_code': f"0x{hw.beta_byte:02X}",
        'threshold': 1.0, 'val_records': ckpt.get('val_records') or VAL_RECORDS,
        'selected_epoch': ckpt.get('epoch'), 'val_macro_f1': ckpt.get('val_f1'),
        'hparams': ckpt.get('hparams'), 'init_from': ckpt.get('init_from'),
        'test_metrics_integer_model': {k: v for k, v in hw_test.items() if k != 'confusion_matrix'},
        'test_confusion_matrix_integer_model': hw_test['confusion_matrix'].tolist(),
        'pytorch_vs_integer_agreement': agree,
        'weight_hex_sha256': {f'w{i}': sha256(out / f'w{i}_posit8.hex') for i in (1, 2, 3)},
        'golden_beats': int(len(sel)),
    }
    with open(out / 'model_card.json', 'w', encoding='utf-8') as f:
        json.dump(card, f, indent=2)
    print(f"\nExport complete -> {out}")


if __name__ == '__main__':
    main()
