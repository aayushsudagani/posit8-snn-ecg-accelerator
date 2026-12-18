"""
test_modules.py — Automated Unit Tests for All SNN Modules
===========================================================
Verifies:
1. Posit 8-bit arithmetic, codebook, and quantization.
2. Fixed-Point 16 quantization and range clamping.
3. Straight-Through Estimator (STE) gradient flow.
4. Delta Modulation spike encoder shapes and outputs.
5. LIF neuron dynamics (Integrate, Leak, Fire, Reset).
6. 3-layer FC-SNN forward pass and parameter count (~97,408 weights).
"""

import unittest
import torch
import numpy as np

from quantization import (
    decode_posit8,
    posit8_quantize,
    fixed_point_16_quantize,
    quantize_tensor,
    get_posit8_codebook,
    posit8_to_bytes,
    fixed_point_16_to_int16
)
from spike_encoder import DeltaModulationEncoder
from lif_neuron import QuantizedLIFNeuron
from fc_snn import FCSNN


class TestSNNModules(unittest.TestCase):

    def test_01_posit8_codebook(self):
        for es in [0, 1, 2]:
            cb = get_posit8_codebook(es=es)
            self.assertEqual(len(cb.raw_table), 256)
            self.assertEqual(decode_posit8(0x00, es=es), 0.0)
            self.assertAlmostEqual(decode_posit8(0x40, es=es), 1.0, places=5)
            self.assertAlmostEqual(decode_posit8(0xC0, es=es), -1.0, places=5)
            self.assertEqual(len(cb.sorted_vals), 255)

    def test_02_quantize_posit8_tensor(self):
        x = torch.tensor([-2.5, -1.0, 0.0, 0.5, 1.0, 3.2], dtype=torch.float32)
        for es in [0, 1, 2]:
            q = posit8_quantize(x, es=es)
            self.assertEqual(q.shape, x.shape)
            self.assertAlmostEqual(q[2].item(), 0.0, places=5)
            self.assertAlmostEqual(q[4].item(), 1.0, places=5)
            self.assertAlmostEqual(q[1].item(), -1.0, places=5)

    def test_03_quantize_bf16_tensor(self):
        x = torch.tensor([-5.0, -1.0, 0.0, 0.5, 1.0, 7.5], dtype=torch.float32)
        q = quantize_tensor(x, mode='bf16')
        self.assertEqual(q.shape, x.shape)
        self.assertAlmostEqual(q[2].item(), 0.0, places=5)
        self.assertAlmostEqual(q[4].item(), 1.0, places=5)

    def test_04_quantize_fix16_tensor(self):
        x = torch.tensor([-5.0, -1.0, 0.0, 0.5, 1.0, 7.5], dtype=torch.float32)
        q = fixed_point_16_quantize(x, frac_bits=12)
        self.assertEqual(q.shape, x.shape)
        # Powers of two and integer values are exact
        self.assertAlmostEqual(q[2].item(), 0.0, places=5)
        self.assertAlmostEqual(q[3].item(), 0.5, places=5)
        self.assertAlmostEqual(q[4].item(), 1.0, places=5)

    def test_05_straight_through_estimator_gradients(self):
        modes = ['fp32', 'bf16', 'fix16', 'posit8_es0', 'posit8_es1', 'posit8_es2']
        for mode in modes:
            x = torch.tensor([0.2, 0.8, -0.4], dtype=torch.float32, requires_grad=True)
            q = quantize_tensor(x, mode=mode)
            loss = (q ** 2).sum()
            loss.backward()
            self.assertIsNotNone(x.grad, f"Gradient missing for mode {mode}")
            self.assertFalse(torch.isnan(x.grad).any(), f"NaN gradient for mode {mode}")
            self.assertFalse((x.grad == 0).all(), f"Zero gradient for mode {mode}")

    def test_05_spike_encoder(self):
        encoder = DeltaModulationEncoder(timesteps=20, threshold=0.5)
        ecg_batch = torch.rand(4, 250)
        spikes = encoder(ecg_batch)
        self.assertEqual(spikes.shape, (20, 4, 250))
        # Spikes must be strictly binary {0.0, 1.0}
        unique_vals = set(spikes.unique().tolist())
        self.assertTrue(unique_vals.issubset({0.0, 1.0}))

    def test_06_lif_neuron_dynamics(self):
        for mode in ['fp32', 'fix16', 'posit8']:
            neuron = QuantizedLIFNeuron(beta=0.9, threshold=1.0, mode=mode)
            v = torch.zeros(2, 10)
            # Step 1: Input current below threshold
            cur = torch.full((2, 10), 0.5)
            s1, v1 = neuron.forward_step(cur, v)
            self.assertEqual(s1.sum().item(), 0.0) # No spike yet
            self.assertTrue((v1 > 0.0).all())

            # Step 2: Strong input pushing over threshold
            cur_strong = torch.full((2, 10), 1.0)
            s2, v2 = neuron.forward_step(cur_strong, v1)
            self.assertTrue((s2 == 1.0).all()) # All fire
            # Hard reset to 0
            self.assertEqual(v2.sum().item(), 0.0)

    def test_07_fc_snn_architecture(self):
        model = FCSNN(input_dim=250, hidden1_dim=256, hidden2_dim=128, output_dim=5, mode='posit8')
        total_weights = (
            model.fc1.weight.numel() +
            model.fc2.weight.numel() +
            model.fc3.weight.numel()
        )
        # Expected: 250*256 + 256*128 + 128*5 = 64000 + 32768 + 640 = 97408
        self.assertEqual(total_weights, 97408)

        # Forward pass test
        spikes_in = torch.randint(0, 2, (15, 2, 250)).float()
        counts, states = model(spikes_in, record_states=True)
        self.assertEqual(counts.shape, (2, 5))
        self.assertIn('v_out', states)
        self.assertEqual(states['v_out'].shape, (15, 2, 5))

    def test_08_hardware_format_export(self):
        w = torch.randn(10, 10)
        p8_bytes = posit8_to_bytes(w, es=1)
        self.assertEqual(p8_bytes.shape, (10, 10))
        self.assertEqual(p8_bytes.dtype, np.uint8)

        f16_ints = fixed_point_16_to_int16(w, frac_bits=12)
        self.assertEqual(f16_ints.shape, (10, 10))
        self.assertEqual(f16_ints.dtype, np.int16)

    def test_09_generic_posit8_honours_es(self):
        # 'posit8' with es=0/2 must not silently fall back to es=1
        x = torch.linspace(-3, 3, 101)
        for es in (0, 1, 2):
            self.assertTrue(torch.equal(quantize_tensor(x, mode='posit8', es=es),
                                        quantize_tensor(x, mode=f'posit8_es{es}')))
        self.assertFalse(torch.equal(quantize_tensor(x, mode='posit8', es=0),
                                     quantize_tensor(x, mode='posit8', es=2)))

    def test_10_aami_metrics(self):
        from metrics import aami_metrics
        y = np.array([0] * 90 + [1] * 5 + [2] * 5)
        m = aami_metrics(y, np.zeros_like(y))      # always predict N
        self.assertAlmostEqual(m['accuracy'], 0.9)
        self.assertAlmostEqual(m['majority_baseline'], 0.9)
        self.assertEqual(m['per_class']['S']['Se'], 0.0)
        self.assertLess(m['macro_f1'], 0.3)

    def test_11_rr_features(self):
        from data_loader import compute_rr_features
        r = np.arange(0, 360 * 20, 360)            # perfectly regular 1 s rhythm
        f = compute_rr_features(r, 10)
        np.testing.assert_allclose(f, 0.5, atol=1e-4)  # all ratios = 1 -> 0.5
        r2 = r.copy(); r2[11] -= 120                # premature beat at index 11
        f2 = compute_rr_features(r2, 11)
        self.assertLess(f2[0], 0.45)                # short pre-RR
        self.assertGreater(f2[1], 0.55)             # compensatory long post-RR

    def test_12_integer_hw_model_matches_pytorch(self):
        # hw_model.py (bit-exact integer reference for the RTL) must reproduce FCSNN exactly
        from hw_model import HwFCSNN, features_to_u8
        from spike_encoder import IntegerRateEncoder
        torch.manual_seed(0)
        for es in (0, 1, 2):
            model = FCSNN(input_dim=40, hidden1_dim=24, hidden2_dim=16, output_dim=5, mode=f'posit8_es{es}', es=es)
            with torch.no_grad():
                for fc in (model.fc1, model.fc2, model.fc3):
                    fc.weight.mul_(4.0)
            ckpt = {'state_dict': model.state_dict(), 'es': es, 'timesteps': 25}
            x = torch.rand(64, 40)
            with torch.no_grad():
                counts_t, _ = model(IntegerRateEncoder(25)(x))
            counts_h, _, _ = HwFCSNN.from_checkpoint(ckpt).run(features_to_u8(x.numpy()))
            np.testing.assert_array_equal(counts_t.numpy().astype(np.int64), counts_h)


if __name__ == '__main__':
    unittest.main()
