import pytest

from config import Config
from data.dataset import TranslationDataset, collate_batch
from data.prepare_data import select_subset
from data.tokenizer import encode, load_tokenizer, train_tokenizer

PAIRS = [
    {"en": "the cat sits on the mat", "de": "die Katze sitzt auf der Matte"},
    {"en": "a dog runs in the park", "de": "ein Hund läuft im Park"},
    {"en": "we like green apples", "de": "wir mögen grüne Äpfel"},
] * 20


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    cfg = Config(checkpoint_dir=tmp_path_factory.mktemp("spm"), vocab_size=100)
    for lang in ("en", "de"):
        train_tokenizer([p[lang] for p in PAIRS], lang, cfg)
    return cfg, *(load_tokenizer(cfg.tokenizer_path(lang)) for lang in ("en", "de"))


def test_subset_is_deterministic_and_skips_empty():
    pairs = [{"en": str(i), "de": str(i)} for i in range(100)] + [{"en": " ", "de": "x"}]
    subset = select_subset(pairs, 10, seed=1)
    assert subset == select_subset(pairs, 10, seed=1)
    assert len(subset) == 10
    assert len(select_subset(pairs, 1000, seed=1)) == 100


def test_special_tokens_and_round_trip(setup):
    cfg, _, de = setup
    assert (de.pad_id(), de.unk_id(), de.bos_id(), de.eos_id()) == (0, 1, 2, 3)
    ids = encode(de, PAIRS[1]["de"], cfg.max_len)
    assert ids[0] == cfg.bos_id and ids[-1] == cfg.eos_id
    assert de.decode(ids) == PAIRS[1]["de"]


def test_truncation_keeps_eos(setup):
    cfg, en, _ = setup
    ids = encode(en, PAIRS[0]["en"] * 50, max_len=8)
    assert len(ids) == 8 and ids[-1] == cfg.eos_id


def test_batch_padding(setup):
    cfg, en, de = setup
    dataset = TranslationDataset(PAIRS[:3], en, de, cfg)
    batch = [dataset[i] for i in range(3)]
    for tensor, sequences in zip(collate_batch(batch, cfg.pad_id), zip(*batch)):
        assert tensor.shape == (3, max(len(s) for s in sequences))
        for row, seq in zip(tensor, sequences):
            assert row[: len(seq)].equal(seq)
            assert (row[len(seq):] == cfg.pad_id).all()
