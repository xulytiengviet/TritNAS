"""Absmean row-wise quantization and reference five-trit packing.
Packing is TNAS-specific, NOT a TCW1/VNN1/B27 wire-format claim.
"""
import numpy as np
import torch

def quantize(w):
    scale = w.detach().abs().mean(dim=-1, keepdim=True).clamp_min(1e-8)
    q = (w / scale).round().clamp(-1, 1)
    return q, scale

def ste(w):
    q, scale = quantize(w)
    return w + (q * scale - w).detach()

def pack5(values):
    a = np.asarray(values).reshape(-1)
    if not np.isin(a, [-1, 0, 1]).all():
        raise ValueError("not balanced trits")
    a = a.astype(np.int16) + 1
    a = np.pad(a, (0, (-len(a)) % 5), constant_values=1)
    return bytes((a.reshape(-1, 5) @ np.array([1,3,9,27,81])).astype(np.uint8))

def unpack5(payload, count):
    if count < 0 or len(payload) != (count + 4)//5:
        raise ValueError("length mismatch")
    a = np.frombuffer(payload, dtype=np.uint8).astype(np.int16)
    if (a >= 243).any():
        raise ValueError("noncanonical byte")
    digits = ((a[:, None] // np.array([1,3,9,27,81])) % 3 - 1).reshape(-1)
    if (digits[count:] != 0).any():
        raise ValueError("noncanonical padding")
    return digits[:count].astype(np.int8)
