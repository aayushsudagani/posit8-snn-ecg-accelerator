"""
config.py — Phase 2 Configuration & Hyperparameters
===================================================
Settings for Recurrent Spiking MLP (rMLP), SMOTE Data Balancing,
Sparsity-Regularized STBP Training, and Decoupled Post-Training Quantization.
"""

import os
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / 'data'
PROCESSED_DATA_DIR = DATA_DIR / 'processed'
MODELS_DIR = BASE_DIR / 'models'
RESULTS_DIR = BASE_DIR / 'results'
ZIP_PATH = BASE_DIR.parent / 'mit-bih-arrhythmia-database-1.0.0.zip'

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# SNN Architecture (rMLP)
INPUT_DIM = 250       # 250 samples per heartbeat window
HIDDEN1_DIM = 256     # Layer 1 recurrent LIF neurons
HIDDEN2_DIM = 128     # Layer 2 recurrent LIF neurons
OUTPUT_DIM = 5        # 5 AAMI classes: N, S, V, F, Q
TIMESTEPS = 25        # Simulation timesteps (T=25)
BETA = 0.9            # Membrane decay rate
THRESHOLD = 1.0       # Firing threshold V_th
DELTA_THRESHOLD = 0.5 # Delta modulation encoder threshold

# Sparsity Regularization (Chu 2022 Hardware-Aware STBP)
SPARSITY_LAMBDA = 0.01  # Penalty coefficient for spike rate deviation
TARGET_RATE = 0.05      # Target spike firing rate: 5% (0.05)

# SMOTE Data Balancing Configuration (applied to the TRAIN split only)
USE_SMOTE = True
SMOTE_K_NEIGHBORS = 5
# Target number of samples per class in the training split.
# Train split (DS1 minus VAL_RECORDS) has roughly N 37.5k, S 744, V 3.2k, F 385, Q 8.
# Moderate oversampling (~3-5x). The old targets inflated F 414 -> 5000 and
# Q 8 -> 2000 (250x copies of 8 beats), which teaches the network noise.
# Classes not listed (N, Q) are left unchanged.
SMOTE_TARGET_COUNTS = {
    1: 3000,   # S
    2: 6000,   # V
    3: 1500,   # F
}

# Input features: 250-sample beat (+ 40 thermometer-coded RR-interval inputs if USE_RR).
# RR features are the main signal for detecting S beats inter-patient,
# but the current RTL expects 250 inputs - keep False for hardware export.
USE_RR = False

# Cross-Entropy logits = spike_counts * LOGIT_SCALE.
# (Old code used spike_counts / T, bounded in [0,1] -> nearly flat softmax.)
LOGIT_SCALE = 1.0

# Training Hyperparameters
BATCH_SIZE = 256
FP32_EPOCHS = 100         # 100 Epochs for full convergence
FINETUNE_EPOCHS = 10      # Decoupled quantization fine-tuning (QAT)
LR_FP32 = 1e-3            # Initial learning rate for FP32 training
LR_FINETUNE = 1e-4        # Lower learning rate for quantization fine-tuning
WEIGHT_DECAY = 1e-4
PATIENCE = 20             # Early stopping patience (on validation macro-F1)


# Supported Number Systems for Evaluation
NUMBER_SYSTEMS = ['fp32', 'posit8_es1', 'posit8_es2', 'posit8_es0', 'fix16', 'bf16']

# Class definitions
CLASS_NAMES = ['N', 'S', 'V', 'F', 'Q']
AAMI_MAPPING = {
    'N': 0, 'L': 0, 'R': 0, 'e': 0, 'j': 0,
    'A': 1, 'a': 1, 'J': 1, 'S': 1,
    'V': 2, 'E': 2,
    'F': 3,
    '/': 4, 'f': 4, 'Q': 4
}
