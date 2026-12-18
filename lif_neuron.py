"""
lif_neuron.py — Custom Leaky Integrate-and-Fire (LIF) Neuron Model
==================================================================
Implements custom PyTorch LIF neuron with injectible quantization for:
- FP32: Standard 32-bit floating point.
- Fixed-Point 16: Signed 16-bit fixed-point (Q4.12 / Q8.8).
- Posit 8-bit: 8-bit Posit format with Straight-Through Estimator (STE).

LIF Dynamics:
1. INTEGRATE:  V(t) = Q(V(t-1) + I(t))
2. LEAK:       V(t) = Q(V(t) * beta)
3. FIRE:       if V(t) > V_th -> S_out(t) = 1 (Fast Sigmoid surrogate gradient)
4. RESET:      V(t) = V(t) * (1 - S_out(t))  (Hard Reset for Hardware/RTL)
"""

import torch
import torch.nn as nn
from quantization import quantize_tensor


class FastSigmoidSurrogate(torch.autograd.Function):
    """
    Fast Sigmoid Surrogate Gradient Function.
    Forward: Heaviside step function: 1.0 if x >= 0 else 0.0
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
    Can be configured in 'fp32', 'fix16', or 'posit8' mode.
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

    def quantize(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == 'fp32':
            return x
        es = self.es
        if self.mode == 'posit8_es0':
            es = 0
        elif self.mode == 'posit8_es1':
            es = 1
        elif self.mode == 'posit8_es2':
            es = 2
        return quantize_tensor(x, mode=self.mode, es=es, frac_bits=self.frac_bits)

    def forward(self, current: torch.Tensor, v_prev: torch.Tensor):
        return self.forward_step(current, v_prev)

    def forward_step(self, current: torch.Tensor, v_prev: torch.Tensor):
        """
        Single timestep update for LIF neuron.
        Args:
            current: Synaptic input current I(t) = W * S_in(t)
            v_prev: Previous membrane potential V(t-1)
        Returns:
            spike: Output spike S(t) in {0, 1}
            v_next: Updated membrane potential V(t) after reset
        """
        # 1. INTEGRATE: add input current to previous membrane potential
        v_int = self.quantize(v_prev + current)

        # 2. LEAK: decay membrane potential
        # Note: beta can also be quantized in hardware mode
        beta_tensor = torch.tensor(self.beta, device=current.device, dtype=current.dtype)
        beta_q = self.quantize(beta_tensor)
        v_decay = self.quantize(v_int * beta_q)

        # 3. FIRE: check against threshold using surrogate gradient
        spike = fast_sigmoid(v_decay - self.threshold, slope=self.surrogate_slope)

        # 4. RESET: hard reset to 0 upon firing (matches digital RTL registers)
        # Using soft reset or hard reset:
        # Hard reset: V = V * (1 - S)
        v_next = self.quantize(v_decay * (1.0 - spike))

        return spike, v_next

    def set_mode(self, mode: str):
        """Switches quantization mode: 'fp32', 'fix16', or 'posit8'"""
        self.mode = mode
