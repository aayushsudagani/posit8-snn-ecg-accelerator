"""
quantization.py — Exact Number System Quantization (FP32, FIX16, BF16, POSIT8) with STE
========================================================================================
Implements:
1. FP32: Standard 32-bit float (identity).
2. FIX16: Signed Fixed-Point Q4.12 with saturation clipping [-8.0, 7.999755859375].
3. BF16: 16-bit Brain Floating-Point.
4. POSIT8: Exact IEEE Posit(8, es) standard (es=0, 1, 2) using cached 256-entry codebooks.
5. STE (Straight-Through Estimator): Forward quantization with backward gradient pass-through.
6. QuantizedLinear: Neural network layer that quantizes weights/biases using STE.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# ---------------------------------------------------------------------------
# Posit 8-bit Exact Arithmetic & Codebook Table
# ---------------------------------------------------------------------------

def decode_posit8(byte_val: int, es: int = 1) -> float:
    """Decodes an 8-bit integer (0..255) into exact IEEE Posit(8, es) float value."""
    byte_val = int(byte_val) & 0xFF
    if byte_val == 0:
        return 0.0
    if byte_val == 0x80:
        return float('nan')

    sign = (byte_val >> 7) & 1
    u = (-byte_val) & 0xFF if sign == 1 else byte_val

    # Regime bits
    r0 = (u >> 6) & 1
    bit_idx = 5
    m = 1
    while bit_idx >= 0:
        bit = (u >> bit_idx) & 1
        if bit == r0:
            m += 1
            bit_idx -= 1
        else:
            bit_idx -= 1
            break

    k = m - 1 if r0 == 1 else -m
    useed = 2 ** (2 ** es)

    # Exponent bits
    exp_val = 0
    exp_bits_read = 0
    while exp_bits_read < es and bit_idx >= 0:
        exp_val = (exp_val << 1) | ((u >> bit_idx) & 1)
        exp_bits_read += 1
        bit_idx -= 1

    if exp_bits_read < es:
        exp_val = exp_val << (es - exp_bits_read)

    # Fraction bits
    frac_val = 0.0
    frac_bits = 0
    while bit_idx >= 0:
        bit = (u >> bit_idx) & 1
        frac_bits += 1
        frac_val += bit * (2.0 ** (-frac_bits))
        bit_idx -= 1

    mantissa = 1.0 + frac_val
    value = (useed ** k) * (2.0 ** exp_val) * mantissa
    if sign == 1:
        value = -value

    return float(value)


class Posit8Codebook:
    """Constructs and caches complete 256-entry Posit(8, es) codebook."""
    _cache = {}

    @classmethod
    def get(cls, es: int = 1, device='cpu'):
        key = (es, str(device))
        if key not in cls._cache:
            vals = []
            for b in range(256):
                v = decode_posit8(b, es=es)
                if math.isnan(v):
                    v = 0.0
                vals.append(v)
            vals = np.array(vals, dtype=np.float32)
            vals = np.sort(vals)
            t = torch.tensor(vals, dtype=torch.float32, device=device)
            cls._cache[key] = t
        return cls._cache[key]


# ---------------------------------------------------------------------------
# Straight-Through Estimator (STE) Autograd Functions
# ---------------------------------------------------------------------------

class Posit8QuantizeSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, es: int = 1):
        codebook = Posit8Codebook.get(es=es, device=x.device)
        orig_shape = x.shape
        x_flat = x.flatten()
        idx = torch.bucketize(x_flat, codebook)
        idx_clamped = torch.clamp(idx, 0, len(codebook) - 1)
        idx_left = torch.clamp(idx - 1, 0, len(codebook) - 1)

        val_right = codebook[idx_clamped]
        val_left = codebook[idx_left]

        choose_left = torch.abs(x_flat - val_left) < torch.abs(x_flat - val_right)
        quantized = torch.where(choose_left, val_left, val_right)
        return quantized.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None


class FixedPoint16QuantizeSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, frac_bits: int = 12):
        scale = 2.0 ** frac_bits
        min_val = - (2.0 ** (15 - frac_bits))
        max_val = (2.0 ** (15 - frac_bits)) - (1.0 / scale)
        x_scaled = torch.round(x * scale) / scale
        x_clamped = torch.clamp(x_scaled, min_val, max_val)
        return x_clamped

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None


class BF16QuantizeSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor):
        return x.to(torch.bfloat16).to(torch.float32)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output


# ---------------------------------------------------------------------------
# High-Level Tensor Quantization Dispatcher
# ---------------------------------------------------------------------------

def quantize_tensor(x: torch.Tensor, mode: str = 'fp32', es: int = 1, frac_bits: int = 12) -> torch.Tensor:
    """Dispatches tensor through chosen quantization STE function."""
    clean_mode = mode.lower().replace('-', '_').replace(' ', '_')
    if clean_mode in ['fp32', 'float32', 'float', 'none', 'identity']:
        return x
    if clean_mode in ['bf16', 'bfloat16']:
        return BF16QuantizeSTE.apply(x)
    if clean_mode in ['fix16', 'fixed16', 'fixedpoint16', 'fixed_point_16']:
        return FixedPoint16QuantizeSTE.apply(x, frac_bits)
    if 'posit8' in clean_mode or 'posit' in clean_mode:
        actual_es = es
        if clean_mode == 'posit8_es0' or clean_mode == 'posit8_0':
            actual_es = 0
        elif clean_mode == 'posit8_es1' or clean_mode == 'posit8_1':
            actual_es = 1
        elif clean_mode == 'posit8_es2' or clean_mode == 'posit8_2':
            actual_es = 2
        return Posit8QuantizeSTE.apply(x, actual_es)
    return x


# ---------------------------------------------------------------------------
# QuantizedLinear Layer
# ---------------------------------------------------------------------------

class QuantizedLinear(nn.Module):
    """
    Quantized Linear Layer with Straight-Through Estimator.
    Quantizes weights (and biases if present) during forward pass.
    """
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        mode: str = 'fp32',
        es: int = 1,
        frac_bits: int = 12
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty((out_features, in_features)))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter('bias', None)
        self.mode = mode
        self.es = es
        self.frac_bits = frac_bits
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def set_mode(self, mode: str, es: int = None):
        self.mode = mode
        if es is not None:
            self.es = es

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        w_q = quantize_tensor(self.weight, mode=self.mode, es=self.es, frac_bits=self.frac_bits)
        b_q = quantize_tensor(self.bias, mode=self.mode, es=self.es, frac_bits=self.frac_bits) if self.bias is not None else None
        return F.linear(input, w_q, b_q)
