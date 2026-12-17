"""Complete encoder-decoder Transformer, shared by training and inference."""
import math

from torch import nn

from config import Config
from models.attention import make_causal_mask, make_padding_mask
from models.decoder import Decoder
from models.encoder import Encoder
from models.positional_encoding import PositionalEncoding


class Transformer(nn.Module):
    def __init__(self, cfg: Config, src_vocab_size: int, tgt_vocab_size: int):
        super().__init__()
        self.pad_id = cfg.pad_id
        self.scale = math.sqrt(cfg.d_model)
        self.src_embed = nn.Embedding(src_vocab_size, cfg.d_model, padding_idx=cfg.pad_id)
        self.tgt_embed = nn.Embedding(tgt_vocab_size, cfg.d_model, padding_idx=cfg.pad_id)
        self.positional = PositionalEncoding(cfg.d_model, cfg.max_len, cfg.dropout)
        layer_args = (cfg.d_model, cfg.num_heads, cfg.d_ff, cfg.dropout)
        self.encoder = Encoder(cfg.num_encoder_layers, *layer_args)
        self.decoder = Decoder(cfg.num_decoder_layers, *layer_args)
        self.output = nn.Linear(cfg.d_model, tgt_vocab_size)
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                # Small values here become roughly unit scale after self.scale.
                nn.init.normal_(module.weight, std=self.scale**-1)
                nn.init.zeros_(module.weight[module.padding_idx].data)

    def encode(self, src):
        """src [B, S] -> memory [B, S, d_model], src_mask, encoder weights."""
        src_mask = make_padding_mask(src, self.pad_id)  # [B, 1, 1, S]
        x = self.positional(self.src_embed(src) * self.scale)
        memory, weights = self.encoder(x, src_mask)
        return memory, src_mask, weights

    def decode(self, tgt, memory, src_mask):
        """tgt [B, T] -> logits [B, T, V], self weights, cross weights."""
        # Block both future positions and padding: [B, 1, T, T]
        tgt_mask = make_padding_mask(tgt, self.pad_id) & make_causal_mask(tgt.size(1), tgt.device)
        x = self.positional(self.tgt_embed(tgt) * self.scale)
        x, self_weights, cross_weights = self.decoder(x, memory, tgt_mask, src_mask)
        return self.output(x), self_weights, cross_weights

    def forward(self, src, tgt):
        """Logits [B, T, tgt_vocab_size]; tgt is the right-shifted decoder input."""
        memory, src_mask, _ = self.encode(src)
        return self.decode(tgt, memory, src_mask)[0]
