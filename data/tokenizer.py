"""SentencePiece training, loading and encoding."""
from pathlib import Path

import sentencepiece as spm

from config import Config


def train_tokenizer(sentences: list[str], lang: str, cfg: Config) -> None:
    """Train one tokenizer and save it to cfg.tokenizer_path(lang)."""
    path = cfg.tokenizer_path(lang)
    path.parent.mkdir(parents=True, exist_ok=True)
    spm.set_random_generator_seed(cfg.seed)
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(sentences),
        model_prefix=str(path.with_suffix("")),  # writes .model and .vocab
        vocab_size=cfg.vocab_size,
        hard_vocab_limit=False,  # allow a smaller vocabulary for tiny corpora
        pad_id=cfg.pad_id,
        unk_id=cfg.unk_id,
        bos_id=cfg.bos_id,
        eos_id=cfg.eos_id,
        num_threads=1,  # reproducible results
    )


def load_tokenizer(path: Path) -> spm.SentencePieceProcessor:
    return spm.SentencePieceProcessor(model_file=str(path))


def encode(sp: spm.SentencePieceProcessor, text: str, max_len: int) -> list[int]:
    """Return [BOS] + tokens + [EOS], truncated to max_len (EOS is always kept)."""
    ids = sp.encode(text)[: max_len - 2]
    return [sp.bos_id()] + ids + [sp.eos_id()]
