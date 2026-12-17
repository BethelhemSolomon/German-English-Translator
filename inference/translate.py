"""Translate English sentences with the trained model.

Run from the project root:
    python -m inference.translate "I love my family."
    python -m inference.translate          (interactive)
"""
import argparse

from config import Config
from data.tokenizer import load_tokenizer
from training.evaluate import load_checkpoint, translate_batch


def load_translator():
    """Return (model, cfg, src_sp, tgt_sp) from the saved checkpoint and tokenizers."""
    cfg = Config()
    model, cfg = load_checkpoint(cfg.checkpoint_dir / "best.pt", cfg.device)
    src_sp = load_tokenizer(cfg.tokenizer_path(cfg.src_lang))
    tgt_sp = load_tokenizer(cfg.tokenizer_path(cfg.tgt_lang))
    return model, cfg, src_sp, tgt_sp


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sentence", nargs="?", help="omit to type sentences one by one")
    args = parser.parse_args()
    model, cfg, src_sp, tgt_sp = load_translator()

    def translate(text: str) -> str:
        return translate_batch(model, [text], src_sp, tgt_sp, cfg)[0]

    if args.sentence:
        print(translate(args.sentence))
        return
    print("Type an English sentence, or press Enter to quit.")
    while text := input("EN: ").strip():
        print(f"DE: {translate(text)}")


if __name__ == "__main__":
    main()
