import math

import pytest
import torch

from config import Config
from models.attention import (MultiHeadAttention, make_causal_mask,
                              make_padding_mask, scaled_dot_product_attention)
from models.positional_encoding import PositionalEncoding
from models.transformer import Transformer

VOCAB = 50


@pytest.fixture
def model():
    torch.manual_seed(0)
    return Transformer(Config(), VOCAB, VOCAB)


def batch():
    """Two BOS ... EOS sequences per side; the second one is padded."""
    src = torch.tensor([[2, 5, 6, 7, 3], [2, 8, 3, 0, 0]])
    tgt = torch.tensor([[2, 9, 10, 3], [2, 11, 3, 0]])
    return src, tgt


def test_attention_matches_hand_calculation():
    q = torch.tensor([[1.0, 0.0]])
    k = torch.eye(2)
    v = torch.tensor([[1.0], [3.0]])
    out, weights = scaled_dot_product_attention(q, k, v)
    first = math.exp(1 / math.sqrt(2)) / (math.exp(1 / math.sqrt(2)) + 1)
    assert weights[0, 0].item() == pytest.approx(first)
    assert out.item() == pytest.approx(first + 3 * (1 - first))


def test_multi_head_shapes_and_mask():
    mha = MultiHeadAttention(d_model=16, num_heads=4, dropout=0.0)
    mask = make_padding_mask(torch.tensor([[5, 5, 5], [5, 0, 0]]), pad_id=0)
    out, weights = mha(torch.randn(2, 6, 16), *[torch.randn(2, 3, 16)] * 2, mask=mask)
    assert out.shape == (2, 6, 16) and weights.shape == (2, 4, 6, 3)
    assert torch.allclose(weights.sum(-1), torch.ones(2, 4, 6))
    assert (weights[1, :, :, 1:] == 0).all()


def test_causal_mask():
    expected = torch.tensor([[1, 0, 0], [1, 1, 0], [1, 1, 1]], dtype=torch.bool)
    assert make_causal_mask(3)[0, 0].equal(expected)


def test_positional_encoding():
    pe = PositionalEncoding(d_model=4, max_len=10, dropout=0.0)
    out = pe(torch.zeros(1, 3, 4))[0]
    assert torch.allclose(out[0], torch.tensor([0.0, 1.0, 0.0, 1.0]))
    expected = [math.sin(2), math.cos(2), math.sin(0.02), math.cos(0.02)]
    assert torch.allclose(out[2], torch.tensor(expected))


def test_forward_and_attention_shapes(model):
    src, tgt = batch()
    assert model(src, tgt).shape == (2, 4, VOCAB)
    memory, src_mask, enc = model.encode(src)
    _, dec_self, cross = model.decode(tgt, memory, src_mask)
    assert len(enc) == len(dec_self) == len(cross) == 3
    assert enc[0].shape == (2, 4, 5, 5)
    assert dec_self[0].shape == (2, 4, 4, 4)
    assert cross[0].shape == (2, 4, 4, 5)


def test_no_peeking_at_future_tokens(model):
    model.eval()
    src, tgt = batch()
    changed = tgt.clone()
    changed[:, 2:] = 20
    assert torch.allclose(model(src, tgt)[:, :2], model(src, changed)[:, :2])


def test_padding_does_not_change_output(model):
    model.eval()
    src, tgt = batch()
    padded = model(src, tgt)[1, :3]
    alone = model(src[1:, :3], tgt[1:, :3])[0]
    assert torch.allclose(padded, alone, atol=1e-5)


def test_all_parameters_get_finite_gradients(model):
    src, tgt = batch()
    logits = model(src, tgt[:, :-1])
    torch.nn.functional.cross_entropy(
        logits.flatten(0, 1), tgt[:, 1:].flatten(), ignore_index=0
    ).backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum() > 0, name
