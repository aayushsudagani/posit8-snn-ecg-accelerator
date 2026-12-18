"""
stdp.py — Spike-Timing-Dependent Plasticity (STDP) Learning Engine
==================================================================
Implements local, bio-inspired learning across all 6 number systems:
1. Classical Pair-Based STDP with exponential traces (LTP & LTD).
2. (Not implemented: lateral inhibition / homeostasis for hidden layers.)
3. Teacher-Guided Supervised STDP for output classification (AAMI 5 classes).
4. Quantization-aware updates: FP32 shadow weights + quantized forward copy for
   FP32, Fix16, BF16, and Posit(8, es) [es=0,1,2].
5. Complete state_dict export compatible with FCSNN for evaluation & RTL export.
"""

import math
import numpy as np
import torch
import torch.nn as nn
from typing import Dict, Tuple, Optional

from quantization import quantize_tensor
from lif_neuron import QuantizedLIFNeuron


class STDPSynapse:
    """
    Synaptic connection layer between two spiking neuron populations with STDP plasticity.
    """
    def __init__(
        self,
        in_features: int,
        out_features: int,
        lr_ltp: float = 1e-4,
        lr_ltd: float = 8e-5,
        tau_pre: float = 20.0,
        tau_post: float = 20.0,
        w_min: float = -2.5,
        w_max: float = 2.5,
        init_range: Optional[Tuple[float, float]] = None,
        mode: str = 'fp32',
        es: int = 1,
        frac_bits: int = 12,
        device: str = 'cpu'
    ):
        self.in_features = in_features
        self.out_features = out_features
        self.lr_ltp = lr_ltp
        self.lr_ltd = lr_ltd
        self.tau_pre = tau_pre
        self.tau_post = tau_post
        self.w_min = w_min
        self.w_max = w_max
        self.mode = mode
        self.es = es
        self.frac_bits = frac_bits
        self.device = device

        # Exponential trace decay constants per timestep
        self.alpha_pre = math.exp(-1.0 / max(tau_pre, 1.0))
        self.alpha_post = math.exp(-1.0 / max(tau_post, 1.0))

        # FP32 "shadow" (master) weights accumulate the small STDP updates.
        # self.weight is the quantized copy used in the forward pass.
        # Without the shadow copy, updates of ~1e-4 are far smaller than the
        # Posit-8 / Q4.12 step size and get rounded away every batch, so the
        # quantized network never learns (previous STDP posit8 results were
        # identical to the SGBP initialisation for this reason).
        if init_range is not None:
            self.weight_fp = torch.empty(out_features, in_features, device=device).uniform_(init_range[0], init_range[1])
        else:
            std = 1.0 / math.sqrt(in_features)
            self.weight_fp = (torch.randn(out_features, in_features, device=device) * std).clamp(w_min, w_max)
        self.weight = self.weight_fp.clone()
        self.quantize_weight()

        # Cumulative weight update accumulator
        self.dw = torch.zeros_like(self.weight)

    def quantize_weight(self):
        """Clamps the FP32 shadow weights and refreshes the quantized forward-pass copy."""
        with torch.no_grad():
            self.weight_fp.clamp_(self.w_min, self.w_max)
            if self.mode != 'fp32':
                self.weight.copy_(quantize_tensor(self.weight_fp, mode=self.mode, es=self.es, frac_bits=self.frac_bits))
            else:
                self.weight.copy_(self.weight_fp)

    def set_weight(self, w: torch.Tensor):
        """Sets the FP32 shadow weights (and the quantized copy)."""
        with torch.no_grad():
            self.weight_fp.copy_(w.to(self.weight_fp.device, self.weight_fp.dtype))
        self.quantize_weight()

    def update_stdp(
        self,
        s_pre: torch.Tensor,
        s_post: torch.Tensor,
        trace_pre: torch.Tensor,
        trace_post: torch.Tensor,
        teacher_mask: Optional[torch.Tensor] = None
    ):
        """
        Computes local pair-based STDP weight adjustments at timestep t.
        s_pre: (batch_size, in_features)
        s_post: (batch_size, out_features)
        trace_pre: (batch_size, in_features)
        trace_post: (batch_size, out_features)
        teacher_mask: (batch_size, out_features) optional supervisory modulation:
                      +1 for target class (LTP favored), -1 / 0 for non-target classes.
        """
        batch_size = s_pre.size(0)
        inv_b = 1.0 / float(batch_size)

        if teacher_mask is not None:
            # Teacher supervisory modulation on output layer (ReSuMe / Supervised Hebbian STDP):
            # Target class receives potentiation driven by pre-synaptic trace
            # Spurious spikes on non-target classes receive anti-Hebbian depression
            target_spikes = (teacher_mask > 0).float()
            err = target_spikes - s_post
            step_dw = self.lr_ltp * torch.mm(err.t(), trace_pre) * inv_b
        else:
            # Classical Pair-Based STDP for hidden feature extraction:
            # LTP: Post-synaptic spike occurs after pre-synaptic activation
            ltp = torch.mm(s_post.t(), trace_pre) * inv_b
            # LTD: Pre-synaptic spike occurs while post-synaptic neuron was recently active
            ltd = torch.mm(trace_post.t(), s_pre) * inv_b
            step_dw = self.lr_ltp * ltp - self.lr_ltd * ltd

        self.dw += step_dw

    def apply_updates(self, weight_decay: float = 1e-4):
        """Applies accumulated STDP delta weights with weight decay and quantization."""
        with torch.no_grad():
            self.weight_fp += self.dw - (weight_decay * self.weight_fp)
            self.quantize_weight()
            self.dw.zero_()


class STDPNetwork(nn.Module):
    """
    3-Layer Spiking Neural Network (250 -> 256 -> 128 -> 5) trained via local STDP.
    """
    def __init__(
        self,
        input_dim: int = 250,
        hidden1_dim: int = 256,
        hidden2_dim: int = 128,
        output_dim: int = 5,
        beta: float = 0.9,
        threshold: float = 1.0,
        mode: str = 'fp32',
        es: int = 1,
        frac_bits: int = 12,
        lr_ltp: float = 1e-4,
        lr_ltd: float = 8e-5,
        device: str = 'cpu'
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden1_dim = hidden1_dim
        self.hidden2_dim = hidden2_dim
        self.output_dim = output_dim
        self.mode = mode
        self.es = es
        self.frac_bits = frac_bits
        self.device = device
        self.timesteps = 25

        # STDP Synapses
        self.syn1 = STDPSynapse(
            input_dim, hidden1_dim,
            lr_ltp=lr_ltp, lr_ltd=lr_ltd,
            mode=mode, es=es, frac_bits=frac_bits, device=device
        )
        self.syn2 = STDPSynapse(
            hidden1_dim, hidden2_dim,
            lr_ltp=lr_ltp, lr_ltd=lr_ltd,
            mode=mode, es=es, frac_bits=frac_bits, device=device
        )
        self.syn3 = STDPSynapse(
            hidden2_dim, output_dim,
            lr_ltp=lr_ltp * 1.5, lr_ltd=lr_ltd * 1.5,
            mode=mode, es=es, frac_bits=frac_bits, device=device
        )

        # Quantized LIF Neurons
        self.lif1 = QuantizedLIFNeuron(beta=beta, threshold=threshold, mode=mode, es=es, frac_bits=frac_bits).to(device)
        self.lif2 = QuantizedLIFNeuron(beta=beta, threshold=threshold, mode=mode, es=es, frac_bits=frac_bits).to(device)
        self.lif3 = QuantizedLIFNeuron(beta=beta, threshold=threshold, mode=mode, es=es, frac_bits=frac_bits).to(device)

    def forward_pass(
        self,
        spikes_in: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        train_stdp: bool = False
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Executes SNN temporal dynamics over T timesteps.
        spikes_in: (timesteps, batch_size, 250)
        targets: (batch_size,) ground-truth class labels (0..4)
        train_stdp: if True, computes and accumulates STDP updates across all 3 layers.
        """
        timesteps, batch_size, _ = spikes_in.size()

        # Initialize neuron membrane potentials
        v1 = torch.zeros(batch_size, self.hidden1_dim, device=self.device)
        v2 = torch.zeros(batch_size, self.hidden2_dim, device=self.device)
        v3 = torch.zeros(batch_size, self.output_dim, device=self.device)

        # Initialize synaptic traces for STDP
        trace_in = torch.zeros(batch_size, self.input_dim, device=self.device)
        trace_h1 = torch.zeros(batch_size, self.hidden1_dim, device=self.device)
        trace_h2 = torch.zeros(batch_size, self.hidden2_dim, device=self.device)
        trace_out = torch.zeros(batch_size, self.output_dim, device=self.device)

        # Accumulator for output spikes
        out_spike_counts = torch.zeros(batch_size, self.output_dim, device=self.device)
        total_spikes_h1 = 0.0
        total_spikes_h2 = 0.0

        # Construct teacher supervisory modulation mask for output layer
        teacher_mask = None
        if train_stdp and targets is not None:
            # 1.0 for correct target class, 0.0 for incorrect classes
            teacher_mask = torch.zeros(batch_size, self.output_dim, device=self.device)
            teacher_mask.scatter_(1, targets.unsqueeze(1), 1.0)

        for t in range(timesteps):
            s_in_t = spikes_in[t] # (batch, 250)

            # --- Layer 1 ---
            # Linear synaptic current: I = s_in @ W1.T
            i1 = torch.mm(s_in_t, self.syn1.weight.t())
            s1, v1 = self.lif1(i1, v1)
            total_spikes_h1 += s1.sum().item()

            # --- Layer 2 ---
            i2 = torch.mm(s1, self.syn2.weight.t())
            s2, v2 = self.lif2(i2, v2)
            total_spikes_h2 += s2.sum().item()

            # --- Layer 3 (Output) ---
            i3 = torch.mm(s2, self.syn3.weight.t())
            s3, v3 = self.lif3(i3, v3)
            out_spike_counts += s3

            if train_stdp:
                # Update exponential pre/post traces
                trace_in = trace_in * self.syn1.alpha_pre + s_in_t
                trace_h1 = trace_h1 * self.syn1.alpha_post + s1
                trace_h2 = trace_h2 * self.syn2.alpha_post + s2
                trace_out = trace_out * self.syn3.alpha_post + s3

                # Compute local STDP updates
                self.syn1.update_stdp(s_in_t, s1, trace_in, trace_h1)
                self.syn2.update_stdp(s1, s2, trace_h1, trace_h2)
                self.syn3.update_stdp(s2, s3, trace_h2, trace_out, teacher_mask=teacher_mask)

        if train_stdp:
            self.syn1.apply_updates()
            self.syn2.apply_updates()
            self.syn3.apply_updates()

        # Firing rates calculation
        denom_h1 = float(self.hidden1_dim * timesteps * batch_size)
        denom_h2 = float(self.hidden2_dim * timesteps * batch_size)
        denom_out = float(self.output_dim * timesteps * batch_size)

        firing_rates = {
            'rate_h1': 100.0 * total_spikes_h1 / max(denom_h1, 1.0),
            'rate_h2': 100.0 * total_spikes_h2 / max(denom_h2, 1.0),
            'rate_out': 100.0 * out_spike_counts.sum().item() / max(denom_out, 1.0)
        }

        return out_spike_counts, firing_rates

    def get_fcsnn_state_dict(self) -> Dict[str, torch.Tensor]:
        """
        Exports weights in standard FCSNN-compatible state_dict format.
        Enables seamless evaluation, checkpoint loading, and RTL export!
        """
        # Export the FP32 shadow weights; FCSNN re-applies the same quantizer in its
        # forward pass, so inference is identical to the quantized STDP network.
        return {
            'fc1.weight': self.syn1.weight_fp.clone().detach(),
            'fc2.weight': self.syn2.weight_fp.clone().detach(),
            'fc3.weight': self.syn3.weight_fp.clone().detach()
        }

    def load_from_state_dict(self, state_dict: Dict[str, torch.Tensor]):
        """Loads weights from FCSNN state_dict (into the FP32 shadow weights)."""
        self.syn1.set_weight(state_dict['fc1.weight'])
        self.syn2.set_weight(state_dict['fc2.weight'])
        self.syn3.set_weight(state_dict['fc3.weight'])
