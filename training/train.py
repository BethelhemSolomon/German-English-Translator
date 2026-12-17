"""Train the Transformer and keep the checkpoint with the best validation loss.

Run from the project root:
    python -m training.train --overfit   (sanity check on 8 sentences)
    python -m training.train             (full training; run again to resume)
"""
import argparse
import json
import os
import time
from dataclasses import asdict

import torch

from config import Config, set_seed
from data.dataset import build_dataloader, collate_batch
from data.tokenizer import load_tokenizer
from models.transformer import Transformer
from training.evaluate import batch_loss, evaluate_loss, greedy_decode


def train_step(model, optimizer, src, tgt, cfg: Config) -> float:
    model.train()
    optimizer.zero_grad()
    loss = batch_loss(model, src, tgt, cfg.pad_id)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
    optimizer.step()
    return loss.item()


def atomic_save(data: dict, path) -> None:
    """Write to a temporary file first, so a crash cannot corrupt the old one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(data, temporary)
    os.replace(temporary, path)


def save_checkpoint(path, model, cfg: Config, epoch: int, val_loss: float) -> None:
    settings = asdict(cfg)
    for key in ("data_dir", "checkpoint_dir", "results_dir", "device"):
        del settings[key]  # machine-specific
    atomic_save({
        "model": model.state_dict(),
        "config": settings,
        "vocab_sizes": (model.src_embed.num_embeddings, model.tgt_embed.num_embeddings),
        "epoch": epoch,
        "val_loss": val_loss,
    }, path)


def overfit(model, optimizer, dataset, tgt_sp, cfg: Config) -> None:
    """A correct pipeline can memorize 8 sentence pairs almost perfectly."""
    src, tgt = collate_batch([dataset[i] for i in range(8)], cfg.pad_id)
    src, tgt = src.to(cfg.device), tgt.to(cfg.device)
    for step in range(1, 301):
        loss = train_step(model, optimizer, src, tgt, cfg)
        if step % 50 == 0:
            print(f"step {step}: loss {loss:.4f}")
    for output, target in zip(greedy_decode(model, src, cfg)[:2], tgt.tolist()):
        print(f"target: {tgt_sp.decode(target)}\nmodel:  {tgt_sp.decode(output)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--overfit", action="store_true", help="sanity check; saves nothing")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    args = parser.parse_args()

    cfg = Config()
    cfg.num_epochs = args.epochs or cfg.num_epochs
    cfg.batch_size = args.batch_size or cfg.batch_size
    if args.overfit:
        cfg.dropout = 0.0
    set_seed(cfg.seed)
    print(f"Device: {cfg.device}")

    train_loader = build_dataloader("train", cfg, shuffle=True)
    src_sp = load_tokenizer(cfg.tokenizer_path(cfg.src_lang))
    tgt_sp = load_tokenizer(cfg.tokenizer_path(cfg.tgt_lang))
    model = Transformer(cfg, src_sp.vocab_size(), tgt_sp.vocab_size()).to(cfg.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)

    if args.overfit:
        overfit(model, optimizer, train_loader.dataset, tgt_sp, cfg)
        return

    val_loader = build_dataloader("validation", cfg)
    cfg.results_dir.mkdir(parents=True, exist_ok=True)
    history, best = [], float("inf")
    last_path = cfg.checkpoint_dir / "last.pt"  # exists only while training is unfinished
    if last_path.exists():
        state = torch.load(last_path, map_location=cfg.device, weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history, best = state["history"], state["best"]
        print(f"Resuming after epoch {len(history)}")

    for epoch in range(len(history) + 1, cfg.num_epochs + 1):
        train_loader.generator.manual_seed(cfg.seed + epoch)  # same order if resumed
        start, total, tokens = time.time(), 0.0, 0
        for step, (src, tgt) in enumerate(train_loader, 1):
            src, tgt = src.to(cfg.device), tgt.to(cfg.device)
            count = (tgt[:, 1:] != cfg.pad_id).sum().item()
            total += train_step(model, optimizer, src, tgt, cfg) * count
            tokens += count
            if step % 100 == 0:
                print(f"  epoch {epoch} step {step}/{len(train_loader)} "
                      f"loss {total / tokens:.4f}")

        train_loss = total / tokens
        val_loss = evaluate_loss(model, val_loader, cfg)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        (cfg.results_dir / "history.json").write_text(json.dumps(history, indent=2))

        note = ""
        if val_loss < best:
            best, note = val_loss, " (saved best.pt)"
            save_checkpoint(cfg.checkpoint_dir / "best.pt", model, cfg, epoch, val_loss)
        atomic_save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "history": history, "best": best}, last_path)
        print(f"Epoch {epoch}: train {train_loss:.4f}  val {val_loss:.4f}  "
              f"{time.time() - start:.0f}s{note}")

    last_path.unlink(missing_ok=True)
    print("Training finished.")


if __name__ == "__main__":
    main()
