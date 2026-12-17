"""Feed-forward network, encoder block and encoder stack.

Blocks use pre-norm, x + Dropout(Sublayer(LayerNorm(x))), which trains more
stably than the original post-norm layout. Each stack ends with a LayerNorm.
"""
from torch import nn

from models.attention import MultiHeadAttention


class FeedForward(nn.Sequential):
    """Position-wise: d_model -> d_ff -> d_model."""

    def __init__(self, d_model: int, d_ff: int, dropout: float):
        super().__init__(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )


class EncoderBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, src_mask):
        h = self.norm1(x)
        h, weights = self.self_attn(h, h, h, src_mask)
        x = x + self.dropout(h)
        x = x + self.dropout(self.ff(self.norm2(x)))
        return x, weights


class Encoder(nn.Module):
    def __init__(self, num_layers, d_model, num_heads, d_ff, dropout):
        super().__init__()
        self.layers = nn.ModuleList(
            EncoderBlock(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, src_mask):
        """Returns [B, S, d_model] and a list of [B, H, S, S], one per layer."""
        all_weights = []
        for layer in self.layers:
            x, weights = layer(x, src_mask)
            all_weights.append(weights)
        return self.norm(x), all_weights
