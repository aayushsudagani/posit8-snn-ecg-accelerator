"""
spike_encoder.py — Delta Modulation Spike Encoder
=================================================
Converts continuous normalized ECG voltage signals (250 samples per heartbeat)
into binary spike trains (shape: [timesteps, batch_size, 250] or [batch_size, 250, timesteps]).

Implements:
1. DeltaModulationEncoder — Delta-modulated integrate-and-threshold encoding:
   At each timestep, continuous input voltage is accumulated. When accumulated potential
   exceeds threshold theta, a spike (1) is emitted and potential is decremented/reset.
2. TemporalDeltaEncoder — Computes temporal derivatives dx/dt between neighboring ECG samples.
3. Fast batch encoding compatible with PyTorch GPU/CPU tensors.
"""

import torch
import torch.nn as nn
import numpy as np


class DeltaModulationEncoder(nn.Module):
    """
    Delta Modulation Spike Encoder.
    Converts continuous ECG features [batch_size, 250] into binary spike trains
    [timesteps, batch_size, 250] over T timesteps.
    
    Equations per neuron i:
      V_acc[t] = V_acc[t-1] + input_voltage[i]
      if V_acc[t] >= threshold:
          spike[t] = 1
          V_acc[t] = V_acc[t] - threshold (or 0)
      else:
          spike[t] = 0
    """
    def __init__(self, timesteps: int = 25, threshold: float = 0.5, adaptive: bool = False):
        super().__init__()
        self.timesteps = timesteps
        self.threshold = threshold
        self.adaptive = adaptive

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (batch_size, 250), normalized to [0, 1].
        Returns:
            spikes: Tensor of shape (timesteps, batch_size, 250), binary {0.0, 1.0}.
        """
        device = x.device
        batch_size, num_features = x.shape
        
        # Output container
        spikes = torch.zeros((self.timesteps, batch_size, num_features), device=device, dtype=torch.float32)
        
        # Accumulator membrane for encoding
        v_acc = torch.zeros_like(x)
        
        # Scaling factor so typical ECG amplitudes generate well-distributed spike trains
        # across the T timesteps without over-saturation or silence
        step_input = x / self.timesteps * 2.0
        th = self.threshold

        for t in range(self.timesteps):
            v_acc = v_acc + step_input
            spike_mask = (v_acc >= th).float()
            spikes[t] = spike_mask
            v_acc = v_acc - (spike_mask * th)
            
        return spikes


class TemporalSlopeDeltaEncoder(nn.Module):
    """
    Encodes the local slope (delta voltage) between consecutive ECG temporal samples.
    If |x[i] - x[i-1]| > threshold -> spike.
    Expands 250 samples over T timesteps.
    """
    def __init__(self, timesteps: int = 25, delta_threshold: float = 0.05):
        super().__init__()
        self.timesteps = timesteps
        self.delta_threshold = delta_threshold

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (batch_size, 250)
        Returns:
            spikes: Tensor of shape (timesteps, batch_size, 250)
        """
        device = x.device
        batch_size, num_features = x.shape
        
        # Compute forward difference along the 250 sample dimension
        diff = torch.zeros_like(x)
        diff[:, 1:] = x[:, 1:] - x[:, :-1]
        
        # Modulate over timesteps with decaying sensitivity
        spikes = torch.zeros((self.timesteps, batch_size, num_features), device=device, dtype=torch.float32)
        for t in range(self.timesteps):
            scale = 1.0 + (t / self.timesteps) * 0.5
            pos_spike = (diff * scale >= self.delta_threshold).float()
            # Also encode absolute magnitude of signal at early timesteps
            mag_spike = (x >= (1.0 - (t + 1) / self.timesteps)).float() * (t % 3 == 0)
            combined = torch.clamp(pos_spike + mag_spike, 0.0, 1.0)
            spikes[t] = combined

        return spikes


def encode_ecg_batch(x: torch.Tensor, timesteps: int = 25, threshold: float = 0.5) -> torch.Tensor:
    """
    Utility function to encode an ECG batch using Delta Modulation.
    """
    encoder = DeltaModulationEncoder(timesteps=timesteps, threshold=threshold)
    return encoder(x)


class IntegerRateEncoder(nn.Module):
    """
    Hardware-exact version of DeltaModulationEncoder (integer arithmetic only).

    Each input feature is first quantized to an 8-bit code u = round(x * 255),
    exactly what the FPGA receives. The float encoder
        v += 2x/T ; spike if v >= 0.5 ; v -= 0.5
    scaled by 2*255*T becomes
        acc += 4u ; spike if acc >= 255*T ; acc -= 255*T
    which uses only integers, so the RTL (rtl/fcsnn_posit/rate_encoder.v)
    reproduces it bit-for-bit.
    """
    def __init__(self, timesteps: int = 25):
        super().__init__()
        self.timesteps = timesteps
        self.threshold_int = 255 * timesteps

    @staticmethod
    def to_u8(x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(torch.round(x * 255.0), 0, 255).to(torch.int32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = self.to_u8(x)
        step = 4 * u
        acc = torch.zeros_like(u)
        spikes = torch.zeros((self.timesteps,) + tuple(x.shape), device=x.device, dtype=torch.float32)
        for t in range(self.timesteps):
            acc = acc + step
            fire = acc >= self.threshold_int
            spikes[t] = fire.float()
            acc = acc - fire.to(torch.int32) * self.threshold_int
        return spikes


def make_encoder(name: str = 'hw_rate', timesteps: int = 25) -> nn.Module:
    """'hw_rate' = IntegerRateEncoder (hardware-exact), 'float_rate' = original DeltaModulationEncoder."""
    if name == 'hw_rate':
        return IntegerRateEncoder(timesteps=timesteps)
    if name == 'float_rate':
        return DeltaModulationEncoder(timesteps=timesteps, threshold=0.5)
    raise ValueError(f"Unknown encoder '{name}'")
