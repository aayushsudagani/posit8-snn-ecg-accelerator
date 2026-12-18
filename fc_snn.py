"""
fc_snn.py — Fully Connected Spiking Neural Network (FC-SNN) Architecture
========================================================================
Implements the 3-layer FC-SNN for ECG arrhythmia classification:
  Input:       250 neurons (ECG window spike train)
  FC Layer 1:  256 LIF neurons (64,000 weights)
  FC Layer 2:  128 LIF neurons (32,768 weights)
  Output:        5 LIF neurons (640 weights: N, S, V, F, Q)
  Total:       97,408 synaptic weights

Supports:
- Swapping number systems ('fp32', 'fix16', 'posit8') for weights and membrane potentials.
- Recording full membrane potential traces and spike histories for verification/plotting.
- Returning accumulated spike counts for argmax classification.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional
from lif_neuron import QuantizedLIFNeuron
from quantization import quantize_tensor


class FCSNN(nn.Module):
    """
    Fully Connected Spiking Neural Network (FC-SNN).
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

        # Synaptic weight layers
        self.fc1 = nn.Linear(input_dim, hidden1_dim, bias=False)
        self.fc2 = nn.Linear(hidden1_dim, hidden2_dim, bias=False)
        self.fc3 = nn.Linear(hidden2_dim, output_dim, bias=False)

        # LIF Neuron layers
        self.lif1 = QuantizedLIFNeuron(beta=beta, threshold=threshold, mode=mode, es=es, frac_bits=frac_bits)
        self.lif2 = QuantizedLIFNeuron(beta=beta, threshold=threshold, mode=mode, es=es, frac_bits=frac_bits)
        self.lif_out = QuantizedLIFNeuron(beta=beta, threshold=threshold, mode=mode, es=es, frac_bits=frac_bits)

        # Initialize weights with standard normal scaled for SNN stability
        self._init_weights()

    def _init_weights(self):
        for m in [self.fc1, self.fc2, self.fc3]:
            nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5))

    def set_mode(self, mode: str):
        """Switches quantization mode across all layers: 'fp32', 'fix16', or 'posit8'"""
        self.mode = mode
        self.lif1.set_mode(mode)
        self.lif2.set_mode(mode)
        self.lif_out.set_mode(mode)

    def get_quantized_weights(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns weights quantized according to current mode with STE"""
        if self.mode == 'fp32':
            return self.fc1.weight, self.fc2.weight, self.fc3.weight
        es = self.es
        if self.mode == 'posit8_es0':
            es = 0
        elif self.mode == 'posit8_es1':
            es = 1
        elif self.mode == 'posit8_es2':
            es = 2
        w1_q = quantize_tensor(self.fc1.weight, mode=self.mode, es=es, frac_bits=self.frac_bits)
        w2_q = quantize_tensor(self.fc2.weight, mode=self.mode, es=es, frac_bits=self.frac_bits)
        w3_q = quantize_tensor(self.fc3.weight, mode=self.mode, es=es, frac_bits=self.frac_bits)
        return w1_q, w2_q, w3_q

    def forward(
        self,
        spikes_in: torch.Tensor,
        record_states: bool = False
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        """
        Forward pass over T timesteps.
        Args:
            spikes_in: Input spike tensor of shape (timesteps, batch_size, 250)
            record_states: If True, returns full membrane potential and spike traces
        Returns:
            spike_counts: Total output spikes per class, shape (batch_size, 5)
            states_dict: (Optional) Dict containing 'v_out', 'v_hidden1', 'v_hidden2', etc.
        """
        timesteps, batch_size, _ = spikes_in.shape
        device = spikes_in.device

        # Get weights (quantized if in fix16 / posit8 mode)
        w1, w2, w3 = self.get_quantized_weights()

        # Initialize membrane potentials
        v1 = torch.zeros((batch_size, self.hidden1_dim), device=device, dtype=torch.float32)
        v2 = torch.zeros((batch_size, self.hidden2_dim), device=device, dtype=torch.float32)
        v_out = torch.zeros((batch_size, self.output_dim), device=device, dtype=torch.float32)

        # Output spike accumulator
        spike_counts = torch.zeros((batch_size, self.output_dim), device=device, dtype=torch.float32)

        # Trace logs if recording
        if record_states:
            v_traces_out = []
            s_traces_out = []
            v_traces_h1 = []
            v_traces_h2 = []

        total_spikes_h1 = 0.0
        total_spikes_h2 = 0.0

        for t in range(timesteps):
            x_t = spikes_in[t]  # (batch_size, 250)

            # Layer 1
            cur1 = F.linear(x_t, w1)
            s1, v1 = self.lif1.forward_step(cur1, v1)

            # Layer 2
            cur2 = F.linear(s1, w2)
            s2, v2 = self.lif2.forward_step(cur2, v2)

            # Layer 3 (Output)
            cur_out = F.linear(s2, w3)
            s_out, v_out = self.lif_out.forward_step(cur_out, v_out)

            # Accumulate output spikes
            spike_counts = spike_counts + s_out

            if record_states:
                total_spikes_h1 += s1.sum().item()
                total_spikes_h2 += s2.sum().item()
                v_traces_out.append(v_out.detach().clone())
                s_traces_out.append(s_out.detach().clone())
                v_traces_h1.append(v1.detach().clone())
                v_traces_h2.append(v2.detach().clone())

        states = None
        if record_states:
            states = {
                'v_out': torch.stack(v_traces_out, dim=0),      # (T, B, 5)
                's_out': torch.stack(s_traces_out, dim=0),      # (T, B, 5)
                'v_h1': torch.stack(v_traces_h1, dim=0),        # (T, B, 256)
                'v_h2': torch.stack(v_traces_h2, dim=0),        # (T, B, 128)
                'spikes_h1_count': total_spikes_h1,
                'spikes_h2_count': total_spikes_h2,
            }

        return spike_counts, states
