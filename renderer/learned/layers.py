"""The layers the kart renderer is built from."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


def timestep_embedding(t, dim=256):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    a = t.float()[:, None] * 1000 * freqs[None]
    return torch.cat([a.cos(), a.sin()], -1)


def _rope_1d(x, pos, base):
    """Rotate the last dim of x (..., N, D) by positions pos (..., N) at log-spaced frequencies."""
    d = x.shape[-1] // 2
    freqs = base ** (-torch.arange(d, device=x.device, dtype=torch.float32) / d)
    a = pos.float()[..., None] * freqs
    cos, sin = a.cos().to(x.dtype), a.sin().to(x.dtype)
    x1, x2 = x[..., :d], x[..., d:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)


def rope_nd(x, pos, base=100.0):
    """Split the head dim of x (B, heads, N, D) into len(pos) even parts, each rotated by one coordinate
    (pos: (B, N, n) or (N, n)); dims left over stay unrotated."""
    n = pos.shape[-1]
    part = (x.shape[-1] // n) // 2 * 2
    pos = pos[:, None] if pos.dim() == 3 else pos[None, None]
    parts = [_rope_1d(x[..., i * part : (i + 1) * part], pos[..., i], base) for i in range(n)]
    return torch.cat(parts + [x[..., n * part :]], -1)


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.q = nn.Linear(width, width)
        self.kv = nn.Linear(width, 2 * width)
        self.out = nn.Linear(width, width)
        self.q_norm = nn.RMSNorm(width // heads)
        self.k_norm = nn.RMSNorm(width // heads)

    def _split(self, x):
        B, N, _ = x.shape
        return x.view(B, N, self.heads, -1).transpose(1, 2)

    def context(self, ctx, k_pos=None, k_rotate=None):
        """The keys and values of the tokens attended to."""
        k, v = self.kv(ctx).chunk(2, -1)
        k, v = self.k_norm(self._split(k)), self._split(v)
        if k_pos is not None:
            rotated = rope_nd(k, k_pos)
            k = torch.where(k_rotate[:, None, :, None], rotated, k) if k_rotate is not None else rotated
        return k, v

    def forward(self, x, context=None, q_pos=None, mask=None):
        """Attention of x to itself, or to a context()."""
        q = self.q_norm(self._split(self.q(x)))
        if q_pos is not None:
            q = rope_nd(q, q_pos)
        k, v = self.context(x, q_pos) if context is None else context
        attn_mask = None if mask is None else mask[:, None, None, :]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return self.out(y.transpose(1, 2).flatten(2))


def mlp(width, ratio=4):
    return nn.Sequential(nn.Linear(width, ratio * width), nn.GELU(approximate="tanh"), nn.Linear(ratio * width, width))


class EncoderBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.n1, self.attn = nn.LayerNorm(width), Attention(width, heads)
        self.n2, self.mlp = nn.LayerNorm(width), mlp(width)

    def forward(self, x, mask):
        x = x + self.attn(self.n1(x), mask=mask)
        return x + self.mlp(self.n2(x))
