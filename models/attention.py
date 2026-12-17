"""Scaled dot-product attention, multi-head attention and the two masks.

Mask convention: boolean, True = "may attend", False = "blocked".
Shapes: B = batch, H = heads, Lq/Lk = query/key length, d_k = d_model // H.
"""
import math

import torch
from torch import nn


def make_padding_mask(ids: torch.Tensor, pad_id: int) -> torch.Tensor:
    """ids [B, L] -> [B, 1, 1, L]; hides PAD keys from every head and query."""
    return (ids != pad_id)[:, None, None, :]


def make_causal_mask(length: int, device=None) -> torch.Tensor:
    """[1, 1, L, L] lower triangle: position i sees only positions <= i."""
    return torch.ones(length, length, dtype=torch.bool, device=device).tril()[None, None]


def scaled_dot_product_attention(q, k, v, mask=None, dropout=None):
    """softmax(Q K^T / sqrt(d_k)) V.

    q [..., Lq, d_k], k [..., Lk, d_k], v [..., Lk, d_v]
    Returns output [..., Lq, d_v] and weights [..., Lq, Lk].
    Every query needs at least one unblocked key, otherwise softmax gives NaN.
    """
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))  # [..., Lq, Lk]
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))  # weight becomes 0
    weights = scores.softmax(dim=-1)
    # The returned weights are pre-dropout, so each row still sums to 1.
    used = weights if dropout is None else dropout(weights)
    return used @ v, weights


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def _split(self, x):
        """[B, L, d_model] -> [B, H, L, d_k]"""
        return x.view(x.size(0), x.size(1), self.num_heads, self.d_k).transpose(1, 2)

    def forward(self, query, key, value, mask=None):
        """Returns output [B, Lq, d_model] and weights [B, H, Lq, Lk]."""
        q = self._split(self.w_q(query))
        k = self._split(self.w_k(key))
        v = self._split(self.w_v(value))
        out, weights = scaled_dot_product_attention(q, k, v, mask, self.dropout)
        out = out.transpose(1, 2).flatten(2)  # join heads: [B, Lq, d_model]
        return self.w_o(out), weights
