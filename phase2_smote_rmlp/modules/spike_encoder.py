"""
spike_encoder.py — Delta Modulation Temporal Spike Encoder
==========================================================
Encodes continuous normalized ECG windows into spike trains using
temporal delta modulation (slope-based spike encoding).
"""

import torch
import torch.nn as nn


class DeltaModulationEncoder(nn.Module):
    """
    Delta Modulation Spike Encoder.
    Converts 1D continuous ECG window (N, 250) into temporal spike trains (T, N, 250).
    """
    def __init__(self, timesteps: int = 25, threshold: float = 0.5):
        super().__init__()
        self.timesteps = timesteps
        self.threshold = threshold

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encodes batch of ECG waveforms.
        Args:
            x: (batch_size, 250) normalized ECG signal in [0, 1]
        Returns:
            spikes: (timesteps, batch_size, 250) binary spike tensor in {0, 1}
        """
        batch_size, window_len = x.shape
        device = x.device
        dtype = x.dtype

        # Compute temporal derivative (rate of change across sample dimension)
        diff = torch.zeros_like(x)
        diff[:, 1:] = x[:, 1:] - x[:, :-1]
        diff[:, 0] = x[:, 0]

        # Normalize difference
        abs_diff = torch.abs(diff)
        diff_max = abs_diff.max(dim=1, keepdim=True)[0] + 1e-8
        norm_diff = abs_diff / diff_max

        # Interpolate/expand over T timesteps
        t_weights = torch.linspace(0.5, 1.5, self.timesteps, device=device, dtype=dtype)
        # Shape: (T, B, 250)
        expanded_activity = norm_diff.unsqueeze(0) * t_weights.unsqueeze(1).unsqueeze(2)

        # Baseline signal amplitude modulation
        amplitude_component = x.unsqueeze(0) * 0.5
        total_activity = expanded_activity + amplitude_component

        # Binary spike generation against threshold
        spikes = (total_activity >= self.threshold).float()
        return spikes
