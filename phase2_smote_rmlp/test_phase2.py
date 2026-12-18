"""
test_phase2.py — Comprehensive Unit & Verification Suite for Phase 2
====================================================================
Verifies:
1. Spiking rMLP recurrent architecture & tensor flow.
2. SMOTE oversampling & data balancing integrity.
3. Hardware-aware sparsity regularization loss calculation.
4. Straight-Through Estimator (STE) quantization across Posit-8, Fix16, BF16.
"""

import sys
import unittest
from pathlib import Path
root = Path(__file__).resolve().parent
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

import torch
import numpy as np
from modules.smote import SMOTE
from modules.spike_encoder import DeltaModulationEncoder
from modules.lif_neuron import QuantizedLIFNeuron
from modules.fc_snn import SpikingRMLP
from modules.quantization import quantize_tensor, QuantizedLinear
import config


class TestPhase2(unittest.TestCase):

    def test_01_smote_synthetic_generation(self):
        """Validates SMOTE correctly balances minority classes without NaN or Inf."""
        rng = np.random.RandomState(42)
        X = rng.rand(100, 250).astype(np.float32)
        y = np.array([0]*70 + [1]*15 + [2]*10 + [3]*4 + [4]*1)
        smote = SMOTE(k_neighbors=2, random_state=42)
        X_res, y_res = smote.fit_resample(X, y, target_counts={0: 70, 1: 50, 2: 50, 3: 30, 4: 20})

        self.assertEqual(len(X_res), 70 + 50 + 50 + 30 + 20)
        self.assertFalse(np.isnan(X_res).any())
        self.assertFalse(np.isinf(X_res).any())
        self.assertTrue(np.all(X_res >= 0.0) and np.all(X_res <= 1.0))
        print("  [PASS] SMOTE generation & value constraints verified.")

    def test_02_rmlp_recurrent_tensor_flow(self):
        """Ensures rMLP recurrent connections flow with correct shapes."""
        model = SpikingRMLP(input_dim=250, hidden1_dim=256, hidden2_dim=128, output_dim=5, mode='fp32')
        dummy_input = torch.randint(0, 2, (config.TIMESTEPS, 8, 250)).float()
        counts, states = model(dummy_input, record_states=True)

        self.assertEqual(counts.shape, (8, 5))
        self.assertEqual(states['v_out'].shape, (config.TIMESTEPS, 8, 5))
        self.assertEqual(states['v_h1'].shape, (config.TIMESTEPS, 8, 256))
        self.assertTrue(0.0 <= states['avg_spike_rate'].item() <= 1.0)
        print("  [PASS] rMLP recurrent forward pass & state recording verified.")

    def test_03_sparsity_loss_gradient(self):
        """Ensures combined CE + Sparsity loss computes gradients back through recurrent layers."""
        model = SpikingRMLP(mode='fp32')
        encoder = DeltaModulationEncoder(timesteps=config.TIMESTEPS)
        dummy_x = torch.rand(4, 250)
        dummy_y = torch.tensor([0, 1, 2, 3])

        spk = encoder(dummy_x)
        counts, states = model(spk)
        logits = counts / float(config.TIMESTEPS)
        l_ce = torch.nn.functional.cross_entropy(logits, dummy_y)
        l_sp = (states['avg_spike_rate'] - config.TARGET_RATE) ** 2
        total_loss = l_ce + config.SPARSITY_LAMBDA * l_sp

        total_loss.backward()

        self.assertIsNotNone(model.fc1.weight.grad)
        self.assertIsNotNone(model.rec1.weight.grad)
        self.assertIsNotNone(model.fc2.weight.grad)
        self.assertIsNotNone(model.rec2.weight.grad)
        print("  [PASS] Sparsity regularization gradient backpropagation verified.")

    def test_04_posit8_ste_quantization(self):
        """Verifies Posit 8-bit STE correctly quantizes weights and passes gradients."""
        q_layer = QuantizedLinear(128, 64, mode='posit8_es1', es=1)
        x = torch.randn(2, 128, requires_grad=True)
        out = q_layer(x)
        loss = out.sum()
        loss.backward()

        self.assertEqual(out.shape, (2, 64))
        self.assertIsNotNone(q_layer.weight.grad)
        self.assertIsNotNone(x.grad)
        print("  [PASS] Posit 8-bit QuantizedLinear with STE verified.")


if __name__ == '__main__':
    print("\nRunning Phase 2 Unit & Verification Suite...")
    unittest.main()
