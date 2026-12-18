"""
test_stdp.py — Automated Unit Tests for Spike-Timing-Dependent Plasticity (STDP)
================================================================================
Verifies:
1. Pre- and post-synaptic exponential trace accumulation and decay.
2. Pair-based STDP weight potentiation (LTP) and depression (LTD).
3. Supervised teacher modulation for target vs. non-target classes.
4. Quantization across all 6 number systems (FP32, Fix16, BF16, Posit8 es=0, 1, 2).
5. STDPNetwork forward dynamics and seamless state_dict loading into FCSNN.
"""

import unittest
import torch
import math
import numpy as np

from stdp import STDPSynapse, STDPNetwork
from fc_snn import FCSNN
from quantization import quantize_tensor


class TestSTDP(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(42)
        np.random.seed(42)

    def test_01_synapse_trace_and_decay(self):
        syn = STDPSynapse(in_features=4, out_features=2, tau_pre=20.0, tau_post=20.0)
        alpha_pre = math.exp(-1.0 / 20.0)
        alpha_post = math.exp(-1.0 / 20.0)

        self.assertAlmostEqual(syn.alpha_pre, alpha_pre, places=5)
        self.assertAlmostEqual(syn.alpha_post, alpha_post, places=5)

        # Single pre spike
        trace = torch.zeros(1, 4)
        s_pre = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        trace = trace * syn.alpha_pre + s_pre
        self.assertAlmostEqual(trace[0, 0].item(), 1.0, places=5)

        # Next step without spike: should decay
        s_pre_empty = torch.zeros(1, 4)
        trace = trace * syn.alpha_pre + s_pre_empty
        self.assertAlmostEqual(trace[0, 0].item(), alpha_pre, places=5)

    def test_02_ltp_ltd_weight_changes(self):
        # Case A: pre spike at t=0, post spike at t=1 (Pre -> Post => LTP expected)
        # Case B: post spike at t=0, pre spike at t=1 (Post -> Pre => LTD expected)
        syn_ltp = STDPSynapse(in_features=1, out_features=1, lr_ltp=0.1, lr_ltd=0.05, mode='fp32')
        syn_ltp.set_weight(torch.full((1, 1), 0.5))

        # Case A (LTP):
        s_pre_0 = torch.tensor([[1.0]])
        s_post_0 = torch.tensor([[0.0]])
        trace_pre = s_pre_0.clone()
        trace_post = s_post_0.clone()
        syn_ltp.update_stdp(s_pre_0, s_post_0, trace_pre, trace_post)

        s_pre_1 = torch.tensor([[0.0]])
        s_post_1 = torch.tensor([[1.0]])
        trace_pre = trace_pre * syn_ltp.alpha_pre + s_pre_1
        trace_post = trace_post * syn_ltp.alpha_post + s_post_1
        syn_ltp.update_stdp(s_pre_1, s_post_1, trace_pre, trace_post)

        syn_ltp.apply_updates(weight_decay=0.0)
        self.assertGreater(syn_ltp.weight.item(), 0.5)

        # Case B (LTD):
        syn_ltd = STDPSynapse(in_features=1, out_features=1, lr_ltp=0.1, lr_ltd=0.1, mode='fp32')
        syn_ltd.set_weight(torch.full((1, 1), 0.5))

        s_pre_0 = torch.tensor([[0.0]])
        s_post_0 = torch.tensor([[1.0]])
        trace_pre = s_pre_0.clone()
        trace_post = s_post_0.clone()
        syn_ltd.update_stdp(s_pre_0, s_post_0, trace_pre, trace_post)

        s_pre_1 = torch.tensor([[1.0]])
        s_post_1 = torch.tensor([[0.0]])
        trace_pre = trace_pre * syn_ltd.alpha_pre + s_pre_1
        trace_post = trace_post * syn_ltd.alpha_post + s_post_1
        syn_ltd.update_stdp(s_pre_1, s_post_1, trace_pre, trace_post)

        syn_ltd.apply_updates(weight_decay=0.0)
        self.assertLess(syn_ltd.weight.item(), 0.5)

    def test_03_teacher_supervision(self):
        # 2 outputs: output 0 is target (teacher mask +1), output 1 is non-target (-1)
        syn = STDPSynapse(in_features=2, out_features=2, lr_ltp=0.05, lr_ltd=0.05, mode='fp32')
        syn.set_weight(torch.zeros(2, 2))

        s_pre = torch.tensor([[1.0, 1.0]])
        s_post = torch.tensor([[1.0, 1.0]])
        trace_pre = torch.tensor([[1.0, 1.0]])
        trace_post = torch.tensor([[1.0, 1.0]])
        teacher_mask = torch.tensor([[1.0, -1.0]])

        syn.update_stdp(s_pre, s_post, trace_pre, trace_post, teacher_mask=teacher_mask)
        syn.apply_updates(weight_decay=0.0)

        self.assertGreater(syn.weight[0, 0].item(), syn.weight[1, 0].item())

    def test_04_quantization_all_modes(self):
        modes = [
            ('fp32', 1),
            ('fix16', 1),
            ('bf16', 1),
            ('posit8_es0', 0),
            ('posit8_es1', 1),
            ('posit8_es2', 2),
        ]
        for mode_name, es in modes:
            base_mode = mode_name
            net = STDPNetwork(
                input_dim=10, hidden1_dim=8, hidden2_dim=6, output_dim=3,
                mode=base_mode, es=es, device='cpu'
            )
            spikes = (torch.rand(5, 2, 10) > 0.5).float()
            targets = torch.tensor([0, 2])
            out_counts, firing_rates = net.forward_pass(spikes, targets=targets, train_stdp=True)

            self.assertEqual(out_counts.shape, (2, 3))
            self.assertIn('rate_h1', firing_rates)
            self.assertIn('rate_h2', firing_rates)
            self.assertIn('rate_out', firing_rates)

            self.assertTrue(torch.all(torch.isfinite(net.syn1.weight)))
            self.assertTrue(torch.all(torch.isfinite(net.syn2.weight)))
            self.assertTrue(torch.all(torch.isfinite(net.syn3.weight)))

    def test_05_export_to_fcsnn(self):
        net = STDPNetwork(
            input_dim=250, hidden1_dim=256, hidden2_dim=128, output_dim=5,
            mode='posit8', es=1, device='cpu'
        )
        state_dict = net.get_fcsnn_state_dict()

        self.assertIn('fc1.weight', state_dict)
        self.assertIn('fc2.weight', state_dict)
        self.assertIn('fc3.weight', state_dict)

        self.assertEqual(state_dict['fc1.weight'].shape, (256, 250))
        self.assertEqual(state_dict['fc2.weight'].shape, (128, 256))
        self.assertEqual(state_dict['fc3.weight'].shape, (5, 128))

        fcsnn = FCSNN(
            input_dim=250, hidden1_dim=256, hidden2_dim=128, output_dim=5,
            mode='posit8', es=1
        )
        fcsnn.load_state_dict(state_dict)

        dummy_input = torch.zeros(25, 2, 250)
        with torch.no_grad():
            spike_counts, _ = fcsnn(dummy_input)
        self.assertEqual(spike_counts.shape, (2, 5))

    def test_06_small_updates_survive_quantization(self):
        # STDP updates (~1e-4) are much smaller than the posit-8 step near 1.0.
        # With FP32 shadow weights they must accumulate instead of being rounded away.
        syn = STDPSynapse(in_features=1, out_features=1, mode='posit8_es1', es=1)
        syn.set_weight(torch.full((1, 1), 1.0))
        for _ in range(2000):
            syn.dw += 1e-4
            syn.apply_updates(weight_decay=0.0)
        self.assertGreater(syn.weight_fp.item(), 1.15)
        self.assertGreater(syn.weight.item(), 1.0)  # quantized copy moved up too


if __name__ == '__main__':
    unittest.main()
