import torch

from config import Config
from models.transformer import Transformer
from training.evaluate import batch_loss, greedy_decode, load_checkpoint
from training.train import save_checkpoint, train_step

VOCAB = 30
SRC = torch.tensor([[2, 5, 6, 7, 3], [2, 8, 9, 3, 0]])
TGT = torch.tensor([[2, 10, 11, 12, 3], [2, 13, 14, 3, 0]])


def tiny_model():
    torch.manual_seed(0)
    cfg = Config(d_model=64, num_heads=2, num_encoder_layers=1, num_decoder_layers=1,
                 d_ff=128, dropout=0.0, max_len=16, device="cpu")
    return Transformer(cfg, VOCAB, VOCAB), cfg


def test_overfits_a_tiny_batch():
    model, cfg = tiny_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(150):
        train_step(model, optimizer, SRC, TGT, cfg)
    model.eval()
    assert batch_loss(model, SRC, TGT, cfg.pad_id).item() < 0.05
    assert greedy_decode(model, SRC, cfg) == [[10, 11, 12], [13, 14]]


def test_greedy_decode_respects_max_length():
    model, cfg = tiny_model()
    outputs = greedy_decode(model, SRC, cfg)
    assert len(outputs) == 2
    assert all(len(ids) < cfg.max_len and cfg.eos_id not in ids for ids in outputs)


def test_checkpoint_round_trip(tmp_path):
    model, cfg = tiny_model()
    model.eval()
    save_checkpoint(tmp_path / "model.pt", model, cfg, epoch=1, val_loss=1.0)
    loaded, loaded_cfg = load_checkpoint(tmp_path / "model.pt", "cpu")
    assert loaded_cfg.d_model == cfg.d_model
    assert torch.equal(model(SRC, TGT), loaded(SRC, TGT))
