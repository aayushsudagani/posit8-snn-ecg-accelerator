"""
main.py — Master Orchestrator for Phase 2: rMLP + SMOTE + Sparsity + Posit-8
=============================================================================
Executes the Chu 2022 Phase 2 pipeline:
1. SMOTE Data Balancing on DS1 Training Set.
2. Stage 1: Full-precision FP32 Spiking rMLP Baseline Training with Sparsity Penalty.
3. Stage 2: Post-Training Quantization (PTQ) & Quantization-Aware Fine-Tuning (QAT).
4. Stage 3: Full Evaluation on AAMI DS2 (49,691 beats) & Comparison Reporting.

Model selection uses a patient-level validation split of DS1; DS2 is only
used for the final reported numbers.
"""

try:  # Windows consoles default to cp1252; avoid UnicodeEncodeError on emoji/log output
    import sys as _sys
    _sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    _sys.stderr.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

import os
import sys
import argparse
from pathlib import Path
root = Path(__file__).resolve().parent
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

import torch
import config
from modules.data_loader import get_phase2_data_loaders, input_dim_for
from modules.train import train_fp32_baseline, finetune_quantized_model
from evaluate import run_full_phase2_evaluation


def main():
    parser = argparse.ArgumentParser(description="Phase 2 Spiking rMLP with SMOTE & Decoupled Posit Quantization")
    parser.add_argument('--mode', type=str, default='all',
                        choices=['all', 'fp32', 'quantize_all', 'posit8_es1', 'posit8_es2', 'posit8_es0', 'fix16', 'bf16', 'eval_only', 'quick_test'],
                        help="Execution mode: 'fp32', 'quantize_all', 'all', 'eval_only', or 'quick_test'")
    parser.add_argument('--epochs', type=int, default=100, help="Epochs to train each model (default: 100)")
    parser.add_argument('--no-early-stop', action='store_true', help="Disable early stopping to force training all requested epochs")
    parser.add_argument('--from-scratch', action='store_true', help="Train quantized models purely from scratch without FP32 warm start")
    parser.add_argument('--batch-size', type=int, default=config.BATCH_SIZE, help="Batch size")
    parser.add_argument('--no-smote', action='store_true', help="Disable SMOTE oversampling for ablation testing")
    parser.add_argument('--rr', action='store_true', default=config.USE_RR, help="Append thermometer-coded RR-interval features (+40 inputs; recommended for class S; RTL expects 250 inputs)")
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu', help="Compute device")
    args = parser.parse_args()
    in_dim = input_dim_for(args.rr)

    total_epochs = args.epochs
    print("\n" + "=" * 76)
    print("🧠 PHASE 2: CLOSING THE ACCURACY GAP (MATCHING CHU 2022)")
    print("   Components: 1. Recurrent MLP (rMLP)")
    print("               2. SMOTE Data Balancing (DS1 Train Only)")
    print("               3. Hardware-Aware Sparsity Regularization (Target: 5%)")
    print("               4. Decoupled Post-Training Quantization (Posit 8-bit)")
    print(f"   Device: {args.device} | Batch Size: {args.batch_size} | Mode: {args.mode} | Epochs per model: {total_epochs}")
    if args.from_scratch:
        print("   Training Strategy: PURE FROM-SCRATCH for all models")
    else:
        print(f"   Training Strategy: FP32 Baseline -> {total_epochs}-Epoch Decoupled QAT Fine-Tuning")
    print("=" * 76 + "\n")

    use_smote = not args.no_smote
    fp32_ckpt_path = str(config.MODELS_DIR / 'rmlp_fp32.pt')

    # Quick test mode for instant verification
    if args.mode == 'quick_test':
        print("⚡ Running Phase 2 Quick Test (1 epoch FP32 + 1 epoch Posit8)...")
        tr_loader, va_loader, te_loader, _ = get_phase2_data_loaders(batch_size=args.batch_size, use_smote=use_smote, use_rr=args.rr)
        train_fp32_baseline(tr_loader, va_loader, te_loader, epochs=1, device=args.device, save_path=fp32_ckpt_path,
                            input_dim=in_dim, use_rr=args.rr)
        finetune_quantized_model('posit8_es1', fp32_ckpt_path, tr_loader, va_loader, te_loader, epochs=1,
                                 device=args.device, input_dim=in_dim, use_rr=args.rr)
        run_full_phase2_evaluation()
        print("✅ Quick Test Completed Successfully!")
        return

    # Evaluation only mode
    if args.mode == 'eval_only':
        run_full_phase2_evaluation()
        return

    # Load data
    tr_loader, va_loader, te_loader, _ = get_phase2_data_loaders(batch_size=args.batch_size, use_smote=use_smote, use_rr=args.rr)

    # Stage 1: Train FP32 baseline (if requested)
    if args.mode in ['all', 'fp32']:
        train_fp32_baseline(tr_loader, va_loader, te_loader, epochs=total_epochs, device=args.device,
                            save_path=fp32_ckpt_path, no_early_stop=args.no_early_stop,
                            input_dim=in_dim, use_rr=args.rr)

    # Stage 2: Quantization Training for remaining models
    quant_targets = []
    if args.mode in ['all', 'quantize_all']:
        quant_targets = ['posit8_es1', 'posit8_es2', 'posit8_es0', 'fix16', 'bf16']
    elif args.mode in ['posit8_es1', 'posit8_es2', 'posit8_es0', 'fix16', 'bf16']:
        quant_targets = [args.mode]

    if quant_targets:
        if not args.from_scratch and not os.path.exists(fp32_ckpt_path):
            print(f"⚠️ Pre-trained FP32 checkpoint not found at {fp32_ckpt_path}. Training quantized models from scratch...")
            args.from_scratch = True

        for q_mode in quant_targets:
            finetune_quantized_model(
                mode=q_mode,
                fp32_ckpt_path=fp32_ckpt_path,
                train_loader=tr_loader,
                val_loader=va_loader,
                test_loader=te_loader,
                epochs=total_epochs,
                device=args.device,
                from_scratch=args.from_scratch,
                no_early_stop=args.no_early_stop,
                input_dim=in_dim,
                use_rr=args.rr
            )

    # Stage 3: Full Evaluation on AAMI DS2
    run_full_phase2_evaluation()
    print("\n🎉 Phase 2 Pipeline Finished Successfully!")



if __name__ == '__main__':
    main()
