import torch

from config import Config
from data.tokenizer import load_tokenizer, train_tokenizer
from models.transformer import Transformer
from training.evaluate import translate_batch
from visualization.attention_plots import get_attention, plot_heatmap, plot_loss


def test_translation_and_attention_plots(tmp_path):
    torch.manual_seed(0)
    cfg = Config(checkpoint_dir=tmp_path, vocab_size=60, max_len=16, device="cpu")
    train_tokenizer(["the cat sits on the mat", "a dog runs in the park"] * 20, "en", cfg)
    sp = load_tokenizer(cfg.tokenizer_path("en"))  # one tokenizer serves both sides here
    model = Transformer(cfg, sp.vocab_size(), sp.vocab_size())

    outputs = translate_batch(model, ["the cat", "a dog runs"], sp, sp, cfg)
    assert len(outputs) == 2 and all(isinstance(text, str) for text in outputs)

    src, tgt, self_w, cross_w = get_attention(model, cfg, sp, sp, "the cat", 3, 4)
    assert self_w.shape == (len(tgt), len(tgt))
    assert cross_w.shape == (len(tgt), len(src))
    assert torch.allclose(cross_w.sum(-1), torch.ones(len(tgt)))
    assert (self_w.triu(1) == 0).all()  # no attention to future tokens

    plot_heatmap(cross_w, src, tgt, "Source", "Test", tmp_path / "heat.png")
    plot_loss([{"epoch": 1, "train_loss": 2.0, "val_loss": 3.0}], tmp_path / "loss.png")
    assert (tmp_path / "heat.png").stat().st_size > 0
    assert (tmp_path / "loss.png").stat().st_size > 0
