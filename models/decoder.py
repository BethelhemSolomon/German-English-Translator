"""Decoder block (masked self-attention, cross-attention, FFN) and stack."""
from torch import nn

from models.attention import MultiHeadAttention
from models.encoder import FeedForward


class DecoderBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, memory, tgt_mask, src_mask):
        h = self.norm1(x)
        h, self_weights = self.self_attn(h, h, h, tgt_mask)
        x = x + self.dropout(h)
        # Queries come from the decoder; keys and values from the encoder.
        h, cross_weights = self.cross_attn(self.norm2(x), memory, memory, src_mask)
        x = x + self.dropout(h)
        x = x + self.dropout(self.ff(self.norm3(x)))
        return x, self_weights, cross_weights


class Decoder(nn.Module):
    def __init__(self, num_layers, d_model, num_heads, d_ff, dropout):
        super().__init__()
        self.layers = nn.ModuleList(
            DecoderBlock(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, memory, tgt_mask, src_mask):
        """Returns [B, T, d_model] and per-layer lists of
        self-attention [B, H, T, T] and cross-attention [B, H, T, S] weights."""
        self_all, cross_all = [], []
        for layer in self.layers:
            x, self_weights, cross_weights = layer(x, memory, tgt_mask, src_mask)
            self_all.append(self_weights)
            cross_all.append(cross_weights)
        return self.norm(x), self_all, cross_all
