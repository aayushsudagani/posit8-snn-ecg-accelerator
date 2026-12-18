"""
fc_snn.py — Spiking Recurrent MLP (rMLP) Architecture (Chu 2022)
================================================================
Implements Spiking Recurrent Multi-Layer Perceptron (rMLP) for ECG classification:
- Input:       250 dimensions (Delta modulation spike train over T=25)
- Hidden 1:    256 LIF neurons with Forward (250->256) + Recurrent (256->256) connections
- Hidden 2:    128 LIF neurons with Forward (256->128) + Recurrent (128->128) connections
- Output:        5 LIF neurons with Forward (128->5) connections
- Total Synaptic Parameters:
    Forward:   250*256 + 256*128 + 128*5 = 64,000 + 32,768 + 640 = 97,408
    Recurrent: 256*256 + 128*128 = 65,536 + 16,384 = 81,920
    Grand Total: 179,328 synaptic weights

Recurrent Dynamics at timestep t:
  I_1(t) = W_fc1 * S_in(t) + W_rec1 * S_1(t-1)
  S_1(t), V_1(t) = LIF_1(I_1(t), V_1(t-1))

  I_2(t) = W_fc2 * S_1(t) + W_rec2 * S_2(t-1)
  S_2(t), V_2(t) = LIF_2(I_2(t), V_2(t-1))

  I_out(t) = W_fc3 * S_2(t)
  S_out(t), V_out(t) = LIF_out(I_out(t), V_out(t-1))
"""

import math
import sys
from pathlib import Path
root = Path(__file__).resolve().parent.parent
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional

try:
    from modules.lif_neuron import QuantizedLIFNeuron
    from modules.quantization import QuantizedLinear
except ImportError:
    from lif_neuron import QuantizedLIFNeuron
    from quantization import QuantizedLinear



class SpikingRMLP(nn.Module):
    """
    Spiking Recurrent Multi-Layer Perceptron (rMLP).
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
        frac_bits: int = 12
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden1_dim = hidden1_dim
        self.hidden2_dim = hidden2_dim
        self.output_dim = output_dim
        self.mode = mode
        self.es = es
        self.frac_bits = frac_bits
        self.timesteps = 25

        # Forward Synaptic Layers (QuantizedLinear supports STE)
        self.fc1 = QuantizedLinear(input_dim, hidden1_dim, bias=False, mode=mode, es=es, frac_bits=frac_bits)
        self.fc2 = QuantizedLinear(hidden1_dim, hidden2_dim, bias=False, mode=mode, es=es, frac_bits=frac_bits)
        self.fc3 = QuantizedLinear(hidden2_dim, output_dim, bias=False, mode=mode, es=es, frac_bits=frac_bits)

        # Recurrent Synaptic Layers (Chu 2022 temporal memory)
        self.rec1 = QuantizedLinear(hidden1_dim, hidden1_dim, bias=False, mode=mode, es=es, frac_bits=frac_bits)
        self.rec2 = QuantizedLinear(hidden2_dim, hidden2_dim, bias=False, mode=mode, es=es, frac_bits=frac_bits)

        # Quantized LIF Neuron Layers
        self.lif1 = QuantizedLIFNeuron(beta=beta, threshold=threshold, mode=mode, es=es, frac_bits=frac_bits)
        self.lif2 = QuantizedLIFNeuron(beta=beta, threshold=threshold, mode=mode, es=es, frac_bits=frac_bits)
        self.lif_out = QuantizedLIFNeuron(beta=beta, threshold=threshold, mode=mode, es=es, frac_bits=frac_bits)

        self._init_weights()

    def _init_weights(self):
        # Kaiming uniform initialization for forward and recurrent weights
        for m in [self.fc1, self.fc2, self.fc3, self.rec1, self.rec2]:
            nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5))
        # Scale recurrent weights slightly to prevent uncontrolled feedback oscillations
        with torch.no_grad():
            self.rec1.weight.mul_(0.5)
            self.rec2.weight.mul_(0.5)

    def set_mode(self, mode: str, es: int = None):
        """Switches quantization mode across all linear layers and neurons."""
        self.mode = mode
        if es is not None:
            self.es = es
        for m in [self.fc1, self.fc2, self.fc3, self.rec1, self.rec2]:
            m.set_mode(mode, self.es)
        self.lif1.set_mode(mode, self.es)
        self.lif2.set_mode(mode, self.es)
        self.lif_out.set_mode(mode, self.es)

    def forward(
        self,
        spikes_in: torch.Tensor,
        record_states: bool = False
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Forward pass over T timesteps.
        Args:
            spikes_in: Input spike tensor of shape (timesteps, batch_size, 250)
            record_states: If True, returns detailed membrane potentials and traces
        Returns:
            spike_counts: Accumulated output spikes per class (batch_size, 5)
            states: Dict containing firing rates, avg_spike_rate, and optional traces
        """
        timesteps, batch_size, _ = spikes_in.shape
        device = spikes_in.device

        # Initialize membrane potentials
        v1 = torch.zeros((batch_size, self.hidden1_dim), device=device, dtype=torch.float32)
        v2 = torch.zeros((batch_size, self.hidden2_dim), device=device, dtype=torch.float32)
        v_out = torch.zeros((batch_size, self.output_dim), device=device, dtype=torch.float32)

        # Initialize recurrent spike states S(t-1)
        spk1_prev = torch.zeros((batch_size, self.hidden1_dim), device=device, dtype=torch.float32)
        spk2_prev = torch.zeros((batch_size, self.hidden2_dim), device=device, dtype=torch.float32)

        # Output spike accumulator
        spike_counts = torch.zeros((batch_size, self.output_dim), device=device, dtype=torch.float32)

        total_spikes_h1 = 0.0
        total_spikes_h2 = 0.0
        total_spikes_out = 0.0

        if record_states:
            v_traces_out, s_traces_out = [], []
            v_traces_h1, v_traces_h2 = [], []

        for t in range(timesteps):
            x_t = spikes_in[t]  # (batch_size, 250)

            # Layer 1: Forward + Recurrent
            cur1 = self.fc1(x_t) + self.rec1(spk1_prev)
            s1, v1 = self.lif1.forward_step(cur1, v1)
            spk1_prev = s1

            # Layer 2: Forward + Recurrent
            cur2 = self.fc2(s1) + self.rec2(spk2_prev)
            s2, v2 = self.lif2.forward_step(cur2, v2)
            spk2_prev = s2

            # Layer 3 (Output): Forward
            cur_out = self.fc3(s2)
            s_out, v_out = self.lif_out.forward_step(cur_out, v_out)

            # Accumulate output spikes
            spike_counts = spike_counts + s_out

            total_spikes_h1 = total_spikes_h1 + s1.sum()
            total_spikes_h2 = total_spikes_h2 + s2.sum()
            total_spikes_out = total_spikes_out + s_out.sum()

            if record_states:
                v_traces_out.append(v_out.detach().clone())
                s_traces_out.append(s_out.detach().clone())
                v_traces_h1.append(v1.detach().clone())
                v_traces_h2.append(v2.detach().clone())

        # Average spike rate calculation across all neurons and timesteps (for Sparsity Loss)
        total_neurons = self.hidden1_dim + self.hidden2_dim + self.output_dim
        total_spike_events = total_spikes_h1 + total_spikes_h2 + total_spikes_out
        avg_spike_rate = total_spike_events / (batch_size * timesteps * total_neurons)

        rate_h1 = total_spikes_h1 / (batch_size * timesteps * self.hidden1_dim)
        rate_h2 = total_spikes_h2 / (batch_size * timesteps * self.hidden2_dim)
        rate_out = total_spikes_out / (batch_size * timesteps * self.output_dim)

        states = {
            'avg_spike_rate': avg_spike_rate,
            'rate_h1': rate_h1.item() if isinstance(rate_h1, torch.Tensor) else rate_h1,
            'rate_h2': rate_h2.item() if isinstance(rate_h2, torch.Tensor) else rate_h2,
            'rate_out': rate_out.item() if isinstance(rate_out, torch.Tensor) else rate_out,
            'spikes_h1_count': total_spikes_h1.item() if isinstance(total_spikes_h1, torch.Tensor) else total_spikes_h1,
            'spikes_h2_count': total_spikes_h2.item() if isinstance(total_spikes_h2, torch.Tensor) else total_spikes_h2,
        }

        if record_states:
            states['v_out'] = torch.stack(v_traces_out, dim=0)   # (T, B, 5)
            states['s_out'] = torch.stack(s_traces_out, dim=0)   # (T, B, 5)
            states['v_h1'] = torch.stack(v_traces_h1, dim=0)     # (T, B, 256)
            states['v_h2'] = torch.stack(v_traces_h2, dim=0)     # (T, B, 128)

        return spike_counts, states


# Drop-in compatibility alias
FCSNN = SpikingRMLP


if __name__ == '__main__':
    print("Testing SpikingRMLP architecture forward pass...")
    model = SpikingRMLP(input_dim=250, hidden1_dim=256, hidden2_dim=128, output_dim=5, mode='fp32')
    dummy_input = torch.randint(0, 2, (25, 4, 250)).float()
    counts, states = model(dummy_input, record_states=True)
    print(f"Output spike counts shape: {counts.shape}")
    print(f"Average spike rate: {states['avg_spike_rate'].item():.4f}")
    print(f"Layer 1 firing rate: {states['rate_h1']*100:.2f}%")
    print(f"Layer 2 firing rate: {states['rate_h2']*100:.2f}%")
    print(f"Output firing rate:  {states['rate_out']*100:.2f}%")
    print(f"Trace v_h1 shape: {states['v_h1'].shape}, v_out shape: {states['v_out'].shape}")
    assert counts.shape == (4, 5)
    print("SpikingRMLP architecture test passed successfully!")
