"""Download IWSLT 2017, save the splits as JSONL and train both tokenizers.

Run from the project root:  python -m data.prepare_data
"""
import json
import random

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from config import Config, set_seed
from data.tokenizer import train_tokenizer


def load_split(split: str, cfg: Config) -> list[dict]:
    """Return one official split as a list of {"en": ..., "de": ...}."""
    path = hf_hub_download(
        cfg.dataset_repo,
        f"{cfg.dataset_name}/{split}/0000.parquet",
        repo_type="dataset",
        revision=cfg.dataset_revision,
    )
    return pq.read_table(path).column("translation").to_pylist()


def select_subset(pairs: list[dict], size: int, seed: int) -> list[dict]:
    """Drop pairs with an empty side, then take a seeded random sample."""
    pairs = [p for p in pairs if p["en"].strip() and p["de"].strip()]
    return random.Random(seed).sample(pairs, min(size, len(pairs)))


def save_jsonl(pairs: list[dict], split: str, cfg: Config) -> None:
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    with open(cfg.data_dir / f"{split}.jsonl", "w", encoding="utf-8") as f:
        for pair in pairs:
            f.write(json.dumps(pair, ensure_ascii=False) + "\n")


def main() -> None:
    cfg = Config()
    set_seed(cfg.seed)

    splits = {name: load_split(name, cfg) for name in ("train", "validation", "test")}
    # Only the training split is subsampled; validation and test stay untouched.
    splits["train"] = select_subset(splits["train"], cfg.train_size, cfg.seed)

    for name, pairs in splits.items():
        save_jsonl(pairs, name, cfg)
        print(f"{name}: {len(pairs)} pairs")

    # Tokenizers see training data only, so nothing leaks from validation/test.
    for lang in (cfg.src_lang, cfg.tgt_lang):
        train_tokenizer([p[lang] for p in splits["train"]], lang, cfg)
        print(f"Saved {cfg.tokenizer_path(lang)}")


if __name__ == "__main__":
    main()
