"""PyTorch dataset and padded batching.

Smoke test from the project root:  python -m data.dataset
"""
import json
from functools import partial

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from config import Config
from data.tokenizer import encode, load_tokenizer


class TranslationDataset(Dataset):
    def __init__(self, pairs, src_sp, tgt_sp, cfg: Config):
        # Encode once up front; 20k sentence pairs easily fit in memory.
        self.examples = [
            (
                torch.tensor(encode(src_sp, p[cfg.src_lang], cfg.max_len)),
                torch.tensor(encode(tgt_sp, p[cfg.tgt_lang], cfg.max_len)),
            )
            for p in pairs
        ]

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]


def collate_batch(batch, pad_id: int):
    """Pad to the longest sequence in the batch: src [B, S], tgt [B, T]."""
    src, tgt = zip(*batch)
    return (
        pad_sequence(src, batch_first=True, padding_value=pad_id),
        pad_sequence(tgt, batch_first=True, padding_value=pad_id),
    )


def build_dataloader(split: str, cfg: Config, shuffle: bool = False) -> DataLoader:
    """split is "train", "validation" or "test"."""
    with open(cfg.data_dir / f"{split}.jsonl", encoding="utf-8") as f:
        pairs = [json.loads(line) for line in f]
    src_sp = load_tokenizer(cfg.tokenizer_path(cfg.src_lang))
    tgt_sp = load_tokenizer(cfg.tokenizer_path(cfg.tgt_lang))
    return DataLoader(
        TranslationDataset(pairs, src_sp, tgt_sp, cfg),
        batch_size=cfg.batch_size,
        shuffle=shuffle,
        generator=torch.Generator().manual_seed(cfg.seed),
        collate_fn=partial(collate_batch, pad_id=cfg.pad_id),
        pin_memory=cfg.device == "cuda",
    )


def main() -> None:
    cfg = Config()
    for split in ("train", "validation", "test"):
        loader = build_dataloader(split, cfg, shuffle=split == "train")
        src, tgt = next(iter(loader))
        examples = loader.dataset.examples
        longest = sum(max(len(s), len(t)) == cfg.max_len for s, t in examples)
        print(f"{split}: {len(examples)} pairs, {len(loader)} batches, "
              f"src {tuple(src.shape)}, tgt {tuple(tgt.shape)}, {longest} at max_len")

    for lang, ids in ((cfg.src_lang, src[0]), (cfg.tgt_lang, tgt[0])):
        sp = load_tokenizer(cfg.tokenizer_path(lang))
        ids = ids[ids != cfg.pad_id].tolist()
        print(f"{lang} ({sp.vocab_size()} tokens): {sp.decode(ids)}")


if __name__ == "__main__":
    main()
