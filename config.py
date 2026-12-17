"""All project settings in one place."""
import random
from dataclasses import dataclass
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent


@dataclass
class Config:
    # Paths
    data_dir: Path = ROOT / "data" / "processed"
    checkpoint_dir: Path = ROOT / "checkpoints"
    results_dir: Path = ROOT / "results"

    # Dataset
    dataset_repo: str = "IWSLT/iwslt2017"
    dataset_revision: str = "refs/convert/parquet"
    dataset_name: str = "iwslt2017-en-de"
    src_lang: str = "en"
    tgt_lang: str = "de"
    train_size: int = 206_112

    # Tokenizers (IDs are shared by English and German)
    vocab_size: int = 8_000
    pad_id: int = 0
    unk_id: int = 1
    bos_id: int = 2
    eos_id: int = 3

    # Model
    d_model: int = 256
    num_heads: int = 4
    num_encoder_layers: int = 3
    num_decoder_layers: int = 3
    d_ff: int = 1024
    dropout: float = 0.1
    max_len: int = 128  # includes BOS and EOS

    # Training
    batch_size: int = 32
    learning_rate: float = 3e-4
    num_epochs: int = 15
    grad_clip: float = 1.0
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    def tokenizer_path(self, lang: str) -> Path:
        return self.checkpoint_dir / f"spm_{lang}.model"


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)  # also seeds all CUDA devices
