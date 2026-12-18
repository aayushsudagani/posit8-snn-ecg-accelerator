"""
hw_model.py — Bit-exact integer reference of the FC-SNN accelerator
===================================================================
This is the CONTRACT between the trained PyTorch model and the RTL in
rtl/fcsnn_posit/. It uses only integer arithmetic, exactly like the hardware:

  Number format   : posit(8, es). Every posit8 value is an integer multiple of
                    minpos = 2^-F with F = 6 * 2^es, so values are held as
                    integers scaled by 2^F (es=1: F=12).
  Input encoder   : u = 8-bit sample (0..255); acc += 4u; spike if acc >= 255*T;
                    acc -= 255*T            (IntegerRateEncoder in spike_encoder.py)
  Synaptic sum    : I = sum of posit weights of the active inputs, accumulated
                    EXACTLY in a wide fixed-point register (a "quire").
  LIF update      : v_int   = round(v_prev + I)          (to posit8)
                    v_decay = round(v_int * beta_q)      (exact product, then posit8)
                    spike   = v_decay >= 1.0             (posit bytes compare as signed ints)
                    v_next  = 0 if spike else v_decay    (hard reset)
  Rounding        : to the NEAREST posit8 value; an exact tie goes to the LOWER
                    value (towards -inf); values beyond +-maxpos saturate.
                    This is exactly what torch.bucketize does in quantization.py.
  Layer order     : layer 2 uses layer-1 spikes of the SAME timestep.
  Classification  : output spike counts over T steps; argmax, first index wins ties.

The PyTorch FCSNN in eval mode computes the same thing in float32. Use
`check_agreement()` to confirm both give identical predictions.
"""

import numpy as np

from quantization import decode_posit8, posit8_to_bytes


class Posit8Int:
    """Integer view of posit(8, es): byte <-> value * 2^F."""

    def __init__(self, es: int):
        self.es = es
        self.F = 6 * (2 ** es)
        self.big = es >= 2   # es=2 products exceed int64 -> use Python ints
        dt = object if self.big else np.int64
        vals = np.zeros(256, dtype=dt)
        for b in range(256):
            if b == 0x80:
                continue  # NaR never occurs (weights/states are clamped)
            v = decode_posit8(b, es)
            vals[b] = int(round(v * (2 ** self.F)))
            assert vals[b] == v * (2 ** self.F), "posit value not on the 2^-F grid"
        self.dec = vals
        # Sorted finite values and their byte codes (posit bytes are monotonic as signed ints)
        codes = [c for c in range(256) if c != 0x80]
        codes.sort(key=lambda c: (c - 256) if c >= 128 else c)
        self.sorted_codes = np.array(codes, dtype=np.int64)
        self.sorted_vals = np.array([vals[c] for c in codes], dtype=dt)

    def decode(self, b: np.ndarray) -> np.ndarray:
        return self.dec[np.asarray(b, dtype=np.int64)]

    def round(self, x: np.ndarray, scale_bits: int) -> np.ndarray:
        """x = integer value * 2^scale_bits (scale_bits >= F). Returns posit bytes."""
        sh = scale_bits - self.F
        sv = self.sorted_vals * (2 ** sh) if self.big else (self.sorted_vals << sh)
        mid2 = sv[:-1] + sv[1:]                       # 2 * midpoints (exact)
        x2 = np.asarray(x) * 2
        # number of midpoints strictly below x  ==  torch.bucketize(right=False)
        idx = np.searchsorted(mid2, x2, side='left')
        return self.sorted_codes[idx]


def int_rate_encode(u: np.ndarray, timesteps: int = 25) -> np.ndarray:
    """u: (B, D) uint8 codes -> spikes (T, B, D) uint8."""
    u = u.astype(np.int64)
    thr = 255 * timesteps
    acc = np.zeros_like(u)
    out = np.zeros((timesteps,) + u.shape, dtype=np.uint8)
    for t in range(timesteps):
        acc += 4 * u
        fire = acc >= thr
        out[t] = fire
        acc -= fire * thr
    return out


def features_to_u8(x: np.ndarray) -> np.ndarray:
    """Same quantization as IntegerRateEncoder.to_u8 (round half to even, clamp)."""
    return np.clip(np.round(x.astype(np.float32) * np.float32(255.0)), 0, 255).astype(np.uint8)


class HwFCSNN:
    """Integer model of the accelerator. Weights are posit8 bytes, shape (out, in)."""

    def __init__(self, w_bytes: list, es: int, beta: float = 0.9, timesteps: int = 25):
        self.p = Posit8Int(es)
        self.w_bytes = [np.asarray(w, dtype=np.uint8) for w in w_bytes]
        self.w_int = [self.p.decode(w) for w in self.w_bytes]
        self.beta_byte = int(posit8_to_bytes(__import__('torch').tensor([beta]), es=es)[0])
        self.beta_int = self.p.decode(np.array([self.beta_byte]))[0]
        self.T = timesteps
        self.ONE = 0x40  # posit byte of 1.0 (any es)

    @classmethod
    def from_checkpoint(cls, ckpt: dict, es: int = None):
        import torch
        es = ckpt.get('es', 1) if es is None else es
        sd = ckpt['state_dict']
        wb = [posit8_to_bytes(sd[k].float(), es=es) for k in ('fc1.weight', 'fc2.weight', 'fc3.weight')]
        return cls(wb, es=es, timesteps=ckpt.get('timesteps', 25))

    def lif(self, v_bytes, I):
        p = self.p
        v_int = p.round(p.decode(v_bytes) + I, p.F)
        prod = p.decode(v_int) * self.beta_int
        v_dec = p.round(prod, 2 * p.F)
        signed = np.where(v_dec >= 128, v_dec - 256, v_dec)
        spike = signed >= self.ONE
        v_next = np.where(spike, 0, v_dec)
        return spike.astype(np.uint8), v_next

    def run(self, u: np.ndarray, trace: bool = False):
        """u: (B, D) uint8. Returns counts (B, 5), preds (B,), optional per-step trace."""
        spikes_in = int_rate_encode(u, self.T)
        B = u.shape[0]
        dims = [w.shape[0] for w in self.w_int]
        v = [np.zeros((B, d), dtype=np.int64) for d in dims]
        counts = np.zeros((B, dims[-1]), dtype=np.int64)
        tr = {'s_in': [], 's1': [], 's2': [], 's3': [], 'v1': [], 'v2': [], 'v3': []} if trace else None
        for t in range(self.T):
            s = spikes_in[t]
            if trace:
                tr['s_in'].append(s.copy())
            for layer, w in enumerate(self.w_int):
                if self.p.big:
                    I = s.astype(object) @ w.T
                else:
                    I = s.astype(np.int64) @ w.T
                s, v[layer] = self.lif(v[layer], I)
                if trace:
                    tr[f's{layer + 1}'].append(s.copy())
                    tr[f'v{layer + 1}'].append(v[layer].copy())
            counts += s
        preds = np.argmax(counts, axis=1)  # first max wins, like torch.argmax
        return counts, preds, tr


def check_agreement(ckpt_path: str, X: np.ndarray, batch: int = 2048, device: str = 'cpu') -> dict:
    """Runs the PyTorch model and the integer model on X; returns agreement stats."""
    import torch
    from evaluate import build_model_from_ckpt
    ckpt = torch.load(ckpt_path, map_location=device)
    model, encoder, _ = build_model_from_ckpt(ckpt, device=device)
    hw = HwFCSNN.from_checkpoint(ckpt)
    same_pred = same_counts = 0
    for i in range(0, len(X), batch):
        xb = X[i:i + batch]
        with torch.no_grad():
            c_t, _ = model(encoder(torch.from_numpy(xb).float()))
        c_t = c_t.numpy().astype(np.int64)
        c_h, p_h, _ = hw.run(features_to_u8(xb))
        same_pred += int((np.argmax(c_t, 1) == p_h).sum())
        same_counts += int((c_t == c_h).all(1).sum())
    n = len(X)
    return {'n': n, 'pred_agreement': same_pred / n, 'count_agreement': same_counts / n}
