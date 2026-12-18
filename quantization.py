"""
quantization.py — Number System Emulator (FP32, Fixed-Point 16, BF16, Posit 8-bit) with STE
======================================================================================
Implements exact hardware-accurate number representation and quantization for:
1. FP32 — Standard 32-bit floating point (identity baseline).
2. Fixed-Point 16 — Signed Q4.12 / Q8.8 fixed-point with saturation clamping.
3. Posit 8-bit — Exact IEEE-compliant Posit(8, es) standard (es=0, 1, or 2).
   Builds the full 256-element codebook for bit-accurate emulation and fast vectorized lookup.
4. BF16 — 16-bit Brain Floating-Point format.
5. Straight-Through Estimator (STE) — Enables surrogate gradient backprop through non-differentiable quantizers.
"""

import math
import torch
import torch.nn as nn
import numpy as np


# ---------------------------------------------------------------------------
# Posit 8-bit Exact Arithmetic & Codebook Table
# ---------------------------------------------------------------------------

def decode_posit8(byte_val: int, es: int = 1) -> float:
    """
    Decodes an 8-bit integer (0..255) into its exact IEEE Posit(8, es) float value.
    
    Standard Posit decoding:
    - 0x00 -> 0.0
    - 0x80 -> NaR (Not a Real)
    - If sign bit = 1: 2's complement of bits is decoded, then negated.
    - Regime: run length m of identical bits (1s: k = m-1; 0s: k = -m)
    - Exponent: next up to es bits
    - Fraction: remaining bits as 1.f
    """
    byte_val = int(byte_val) & 0xFF
    if byte_val == 0:
        return 0.0
    if byte_val == 0x80:
        # NaR - represented as NaN / sentinel
        return float('nan')
    
    sign = (byte_val >> 7) & 1
    if sign == 1:
        # Two's complement for negative posit
        u = (-byte_val) & 0xFF
    else:
        u = byte_val

    # Bit 6 is the first regime bit
    r0 = (u >> 6) & 1
    bit_idx = 5
    m = 1
    while bit_idx >= 0:
        bit = (u >> bit_idx) & 1
        if bit == r0:
            m += 1
            bit_idx -= 1
        else:
            bit_idx -= 1  # consume terminating bit
            break
            
    if r0 == 1:
        k = m - 1
    else:
        k = -m

    useed = 2 ** (2 ** es)

    # Exponent bits (up to es bits)
    exp_val = 0
    exp_bits_read = 0
    while exp_bits_read < es and bit_idx >= 0:
        exp_val = (exp_val << 1) | ((u >> bit_idx) & 1)
        exp_bits_read += 1
        bit_idx -= 1
    
    if exp_bits_read < es:
        exp_val = exp_val << (es - exp_bits_read)

    # Fraction bits (remaining bits)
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
    """
    Constructs and caches the complete 256-entry Posit(8, es) codebook
    for fast vectorized PyTorch GPU/CPU tensor quantization.
    """
    def __init__(self, es: int = 1):
        self.es = es
        self.raw_table = np.zeros(256, dtype=np.float32)
        self.byte_to_val = {}
        self.val_to_byte = {}

        for b in range(256):
            val = decode_posit8(b, es=es)
            self.raw_table[b] = val
            self.byte_to_val[b] = val

        # Handle NaR for numerical stability by clamping to max finite value
        valid_indices = [b for b in range(256) if b != 0x80]
        finite_vals = np.array([self.raw_table[b] for b in valid_indices], dtype=np.float32)
        
        # Sort distinct finite values for binary search / bucketize
        self.sorted_vals = np.sort(finite_vals)
        self.max_val = float(np.max(self.sorted_vals))
        self.min_val = float(np.min(self.sorted_vals))

        # Precompute midpoints between adjacent sorted Posit levels for exact nearest-neighbor bucketize
        midpoints = (self.sorted_vals[:-1] + self.sorted_vals[1:]) / 2.0

        # PyTorch cached tensors
        self.sorted_tensor = torch.from_numpy(self.sorted_vals)
        self.midpoints_tensor = torch.from_numpy(midpoints)
        
        # Build mapping from sorted float value to byte code
        self.val_to_byte_map = {}
        for b in valid_indices:
            v = float(self.raw_table[b])
            self.val_to_byte_map[v] = b


# Default global codebooks for es=0, es=1, and es=2
_POSIT8_ES0 = Posit8Codebook(es=0)
_POSIT8_ES1 = Posit8Codebook(es=1)
_POSIT8_ES2 = Posit8Codebook(es=2)


def get_posit8_codebook(es: int = 1) -> Posit8Codebook:
    if es == 0:
        return _POSIT8_ES0
    elif es == 1:
        return _POSIT8_ES1
    elif es == 2:
        return _POSIT8_ES2
    return Posit8Codebook(es=es)


def posit8_quantize(x: torch.Tensor, es: int = 1) -> torch.Tensor:
    """
    Quantizes an arbitrary PyTorch tensor to 8-bit Posit representation
    by mapping each value to its nearest representable Posit(8, es) value.
    Uses precomputed decision boundary midpoints for ultra-fast vectorized round-to-nearest.
    """
    cb = get_posit8_codebook(es)
    device = x.device
    dtype = x.dtype
    
    # Ensure cached tensors reside on correct device/dtype
    if cb.midpoints_tensor.device != device or cb.midpoints_tensor.dtype != dtype:
        cb.midpoints_tensor = cb.midpoints_tensor.to(device=device, dtype=dtype)
        cb.sorted_tensor = cb.sorted_tensor.to(device=device, dtype=dtype)

    # Clamp input to [min_val, max_val]
    x_clamped = torch.clamp(x, min=cb.min_val, max=cb.max_val)
    
    # Exact nearest Posit projection via single boundary bucketize
    idx = torch.bucketize(x_clamped, cb.midpoints_tensor)
    return cb.sorted_tensor[idx]


def posit8_to_bytes(x: torch.Tensor, es: int = 1) -> np.ndarray:
    """
    Converts a float tensor to an array of uint8 Posit-8 byte values (0x00 - 0xFF).
    Used for exporting weights and stimulus to FPGA hex/coe memory files.
    """
    cb = get_posit8_codebook(es)
    q_tensor = posit8_quantize(x, es=es).detach().cpu().numpy()
    out_bytes = np.zeros(q_tensor.shape, dtype=np.uint8)
    
    flat_q = q_tensor.flatten()
    flat_out = np.zeros(len(flat_q), dtype=np.uint8)
    for i, v in enumerate(flat_q):
        # Exact match lookup
        if float(v) in cb.val_to_byte_map:
            flat_out[i] = cb.val_to_byte_map[float(v)]
        else:
            best_b = 0
            best_dist = float('inf')
            for val_f, b in cb.val_to_byte_map.items():
                d = abs(val_f - float(v))
                if d < best_dist:
                    best_dist = d
                    best_b = b
            flat_out[i] = best_b
            
    return flat_out.reshape(q_tensor.shape)


# ---------------------------------------------------------------------------
# BF16 (Brain Floating Point 16-bit) Quantization
# ---------------------------------------------------------------------------

def bf16_quantize(x: torch.Tensor) -> torch.Tensor:
    """
    Quantizes tensor to 16-bit Brain Floating Point (BF16) format:
    1 sign bit, 8 exponent bits (same as FP32), 7 mantissa bits.
    """
    return x.to(torch.bfloat16).to(x.dtype)


def bf16_to_uint16(x: torch.Tensor) -> np.ndarray:
    """
    Converts a float tensor to 16-bit unsigned integer hex representation of BF16.
    """
    bf = x.to(torch.bfloat16)
    return bf.view(torch.int16).detach().cpu().numpy().astype(np.uint16)


# ---------------------------------------------------------------------------
# Fixed-Point 16-bit Quantization
# ---------------------------------------------------------------------------

def fixed_point_16_quantize(x: torch.Tensor, frac_bits: int = 12) -> torch.Tensor:
    """
    Quantizes tensor to signed 16-bit fixed-point format (e.g., Q4.12 by default).
    Total bits = 16: 1 sign bit, (15 - frac_bits) integer bits, frac_bits fractional bits.
    Range: [-2^(15-frac_bits), (2^(15-frac_bits)) - 2^(-frac_bits)]
    """
    scale = 2.0 ** frac_bits
    min_val = -(2.0 ** 15) / scale
    max_val = ((2.0 ** 15) - 1.0) / scale
    
    # Clamp to signed 16-bit range
    x_clamped = torch.clamp(x, min=min_val, max=max_val)
    # Round to nearest integer step
    x_quant = torch.round(x_clamped * scale) / scale
    return x_quant


def fixed_point_16_to_int16(x: torch.Tensor, frac_bits: int = 12) -> np.ndarray:
    """
    Converts a float tensor to 16-bit signed integers for FPGA BRAM (.coe / .hex).
    """
    scale = 2.0 ** frac_bits
    min_int = -32768
    max_int = 32767
    x_clamped = torch.clamp(x * scale, min=min_int, max=max_int)
    int16_arr = torch.round(x_clamped).detach().cpu().numpy().astype(np.int16)
    return int16_arr


# ---------------------------------------------------------------------------
# Straight-Through Estimator (STE) Autograd Wrapper
# ---------------------------------------------------------------------------

class QuantizeSTE(torch.autograd.Function):
    """
    Straight-Through Estimator (STE) Autograd Function.
    Forward Pass:
      Applies the non-differentiable quantization function (Posit-8, Fix-16, BF16).
    Backward Pass:
      Bypasses quantization derivative and passes gradient straight through:
      dL/dx = dL/dy
    """
    @staticmethod
    def forward(ctx, x: torch.Tensor, mode: str = 'fp32', es: int = 1, frac_bits: int = 12):
        mode_clean = mode.lower().replace('-', '_').replace(' ', '_').replace(',', '_')
        if mode_clean in ['fix16', 'fixedpoint16', 'fixed_point_16', 'fixed16']:
            mode_clean = 'fix16'
        elif mode_clean in ['posit8_es0', 'posit8_0', 'posit_8_0', 'es0']:
            mode_clean = 'posit8_es0'
        elif mode_clean in ['posit8_es1', 'posit8_1', 'posit_8_1', 'es1']:
            mode_clean = 'posit8_es1'
        elif mode_clean in ['posit8', 'posit_8', 'posit']:
            # Generic 'posit8' must honour the es argument (previously it was
            # silently forced to es=1, so es=0/es=2 runs were really es=1).
            if int(es) not in (0, 1, 2):
                raise ValueError(f"Unsupported posit8 es={es}")
            mode_clean = f'posit8_es{int(es)}'
        elif mode_clean in ['posit8_es2', 'posit8_2', 'posit_8_2', 'es2']:
            mode_clean = 'posit8_es2'
        elif mode_clean in ['bf16', 'bfloat16', 'brainfloat16', 'brain_floating']:
            mode_clean = 'bf16'
        elif mode_clean in ['fp32', 'float32', 'standard']:
            mode_clean = 'fp32'

        ctx.mode = mode_clean
        if mode_clean == 'fp32':
            return x
        elif mode_clean == 'bf16':
            return bf16_quantize(x)
        elif mode_clean == 'fix16':
            return fixed_point_16_quantize(x, frac_bits=frac_bits)
        elif mode_clean == 'posit8_es0':
            return posit8_quantize(x, es=0)
        elif mode_clean == 'posit8_es1':
            return posit8_quantize(x, es=1)
        elif mode_clean == 'posit8_es2':
            return posit8_quantize(x, es=2)
        else:
            raise ValueError(f"Unknown quantization mode: {mode}")

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None, None, None


def quantize_tensor(x: torch.Tensor, mode: str = 'fp32', es: int = 1, frac_bits: int = 12) -> torch.Tensor:
    """
    Unified quantization interface with STE support.
    mode: 'fp32', 'bf16', 'fix16', 'posit8_es0', 'posit8_es1', 'posit8_es2', or 'posit8'
    """
    if mode == 'fp32':
        return x
    return QuantizeSTE.apply(x, mode, es, frac_bits)
