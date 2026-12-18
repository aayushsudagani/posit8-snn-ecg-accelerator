"""
lif_neuron.py — Leaky Integrate-and-Fire (LIF) Neuron Model with Quantization
=============================================================================
LIF Dynamics:
1. INTEGRATE:  V(t) = Q(V(t-1) + I(t))
2. LEAK:       V(t) = Q(V(t) * beta)
3. FIRE:       if V(t) >= V_th -> S_out(t) = 1 (Fast Sigmoid surrogate gradient)
4. RESET:      V(t) = Q(V(t) * (1 - S_out(t)))  (Hard Reset for FPGA/RTL)
"""

import sys
from pathlib import Path
root = Path(__file__).resolve().parent.parent
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

import torch
import torch.nn as nn

try:
    from modules.quantization import quantize_tensor
except ImportError:
    from quantization import quantize_tensor




class FastSigmoidSurrogate(torch.autograd.Function):
    """
    Fast Sigmoid Surrogate Gradient Function.
    Forward: Heaviside step: 1.0 if x >= 0 else 0.0
    Backward: Derivative of fast sigmoid: 1 / (1 + slope * |x|)^2
    """
    @staticmethod
    def forward(ctx, x: torch.Tensor, slope: float = 25.0):
        ctx.save_for_backward(x)
        ctx.slope = slope
        return (x >= 0.0).float()

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        grad = grad_output / ((ctx.slope * torch.abs(x) + 1.0) ** 2)
        return grad, None


def fast_sigmoid(x: torch.Tensor, slope: float = 25.0) -> torch.Tensor:
    return FastSigmoidSurrogate.apply(x, slope)


class QuantizedLIFNeuron(nn.Module):
    """
    Quantized Leaky Integrate-and-Fire (LIF) Neuron Layer.
    """
    def __init__(
        self,
        beta: float = 0.9,
        threshold: float = 1.0,
        mode: str = 'fp32',
        es: int = 1,
        frac_bits: int = 12,
        surrogate_slope: float = 25.0
    ):
        super().__init__()
        self.beta = beta
        self.threshold = threshold
        self.mode = mode
        self.es = es
        self.frac_bits = frac_bits
        self.surrogate_slope = surrogate_slope

    def set_mode(self, mode: str, es: int = None):
        self.mode = mode
        if es is not None:
            self.es = es

    def quantize(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == 'fp32':
            return x
        actual_es = self.es
        if self.mode == 'posit8_es0':
            actual_es = 0
        elif self.mode == 'posit8_es1':
            actual_es = 1
        elif self.mode == 'posit8_es2':
            actual_es = 2
        return quantize_tensor(x, mode=self.mode, es=actual_es, frac_bits=self.frac_bits)

    def forward(self, current: torch.Tensor, v_prev: torch.Tensor):
        return self.forward_step(current, v_prev)

    def forward_step(self, current: torch.Tensor, v_prev: torch.Tensor):
        """
        Single timestep update for LIF neuron.
        Args:
            current: Synaptic input current I(t)
            v_prev: Previous membrane potential V(t-1)
        Returns:
            spike: Output spike S(t) in {0, 1}
            v_next: Updated membrane potential V(t) after reset
        """
        # 1. INTEGRATE: add input current to previous membrane potential
        v_int = self.quantize(v_prev + current)

        # 2. LEAK: decay membrane potential
        beta_tensor = torch.tensor(self.beta, device=current.device, dtype=current.dtype)
        beta_q = self.quantize(beta_tensor)
        v_decay = self.quantize(v_int * beta_q)

        # 3. FIRE: check against threshold using surrogate gradient
        spike = fast_sigmoid(v_decay - self.threshold, self.surrogate_slope)

        # 4. RESET: hard reset to 0 upon firing
        v_next = self.quantize(v_decay * (1.0 - spike))

        return spike, v_next
