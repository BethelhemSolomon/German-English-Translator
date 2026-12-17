"""Test loss, greedy decoding and SacreBLEU for the best checkpoint.

Run from the project root:
    python -m training.evaluate              (full test set)
    python -m training.evaluate --limit 200  (quick check)
"""
import argparse
import json

import sacrebleu
import torch
from torch.nn.functional import cross_entropy

from config import Config
from data.dataset import build_dataloader
from data.tokenizer import encode, load_tokenizer
from models.transformer import Transformer


def load_checkpoint(path, device: str):
    """Rebuild the model from the saved settings. Returns (model, cfg)."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    cfg = Config(**checkpoint["config"])  # paths and device stay local
    model = Transformer(cfg, *checkpoint["vocab_sizes"]).to(device)
    model.load_state_dict(checkpoint["model"])
    return model.eval(), cfg


def batch_loss(model, src, tgt, pad_id: int, reduction: str = "mean"):
    """Teacher forcing: the input drops the last token, the target drops BOS.

    input:  BOS w1 w2 EOS        (tgt[:, :-1])
    target: w1  w2 EOS PAD       (tgt[:, 1:])
    """
    logits = model(src, tgt[:, :-1])  # [B, T-1, V]
    return cross_entropy(logits.flatten(0, 1), tgt[:, 1:].flatten(),
                         ignore_index=pad_id, reduction=reduction)


@torch.no_grad()
def evaluate_loss(model, loader, cfg: Config) -> float:
    """Average cross-entropy per non-padding target token."""
    model.eval()
    total, tokens = 0.0, 0
    for src, tgt in loader:
        src, tgt = src.to(cfg.device), tgt.to(cfg.device)
        total += batch_loss(model, src, tgt, cfg.pad_id, "sum").item()
        tokens += (tgt[:, 1:] != cfg.pad_id).sum().item()
    return total / tokens


@torch.no_grad()
def greedy_decode(model, src, cfg: Config) -> list[list[int]]:
    """src [B, S] -> one list of token IDs per sentence, without BOS/EOS."""
    model.eval()
    memory, src_mask, _ = model.encode(src)  # the encoder runs only once
    out = torch.full((src.size(0), 1), cfg.bos_id, device=src.device)
    done = torch.zeros(src.size(0), dtype=torch.bool, device=src.device)
    for _ in range(cfg.max_len - 1):
        logits = model.decode(out, memory, src_mask)[0]
        token = logits[:, -1].argmax(-1).masked_fill(done, cfg.pad_id)
        out = torch.cat([out, token[:, None]], dim=1)
        done |= token == cfg.eos_id
        if done.all():
            break
    results = []
    for ids in out[:, 1:].tolist():
        results.append(ids[: ids.index(cfg.eos_id)] if cfg.eos_id in ids else ids)
    return results


def translate_batch(model, sentences, src_sp, tgt_sp, cfg: Config) -> list[str]:
    ids = [torch.tensor(encode(src_sp, s, cfg.max_len)) for s in sentences]
    src = torch.nn.utils.rnn.pad_sequence(ids, batch_first=True, padding_value=cfg.pad_id)
    return [tgt_sp.decode(out) for out in greedy_decode(model, src.to(cfg.device), cfg)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="translate only the first N test pairs")
    args = parser.parse_args()

    cfg = Config()
    model, cfg = load_checkpoint(cfg.checkpoint_dir / "best.pt", cfg.device)
    src_sp = load_tokenizer(cfg.tokenizer_path(cfg.src_lang))
    tgt_sp = load_tokenizer(cfg.tokenizer_path(cfg.tgt_lang))

    test_loss = evaluate_loss(model, build_dataloader("test", cfg), cfg)
    print(f"Test loss (full test set): {test_loss:.4f}")

    with open(cfg.data_dir / "test.jsonl", encoding="utf-8") as f:
        pairs = [json.loads(line) for line in f][: args.limit]
    predictions = []
    for start in range(0, len(pairs), cfg.batch_size):
        sources = [p[cfg.src_lang] for p in pairs[start : start + cfg.batch_size]]
        predictions += translate_batch(model, sources, src_sp, tgt_sp, cfg)
        print(f"\rTranslated {len(predictions)}/{len(pairs)}", end="", flush=True)
    bleu = sacrebleu.corpus_bleu(predictions, [[p[cfg.tgt_lang] for p in pairs]])
    print(f"\n{bleu}")

    cfg.results_dir.mkdir(parents=True, exist_ok=True)
    metrics = {"test_loss": test_loss, "bleu": bleu.score, "bleu_sentences": len(pairs)}
    (cfg.results_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=2))
    with open(cfg.results_dir / "test_translations.jsonl", "w", encoding="utf-8") as f:
        for pair, prediction in zip(pairs, predictions):
            row = {**pair, "prediction": prediction}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    for pair, prediction in zip(pairs[:3], predictions[:3]):
        print(f"\nEN:    {pair['en']}\nDE:    {pair['de']}\nModel: {prediction}")


if __name__ == "__main__":
    main()
