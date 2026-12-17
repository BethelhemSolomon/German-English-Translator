# English-to-German Translation with an Encoder–Decoder Transformer

A Transformer written by hand in PyTorch and trained on IWSLT 2017. It does not use `nn.Transformer`, `nn.MultiheadAttention`, the built-in encoder/decoder modules or built-in attention.

## Architecture

| Setting | Value |
|---|---|
| Model width (`d_model`) | 256 |
| Attention heads | 4 (64 dimensions each) |
| Encoder / decoder layers | 3 / 3 |
| Feed-forward width | 1024 |
| Dropout | 0.1 |
| Maximum length | 128 tokens, including BOS and EOS |
| Parameters | about 11.7 million |

Each sublayer uses **pre-norm**: `x + Dropout(Sublayer(LayerNorm(x)))`, with a final LayerNorm after each stack. The original paper normalizes after the residual addition; pre-norm was chosen because it trains more stably.

### Overall model

```mermaid
flowchart TB
    subgraph ENC["Encoder, 3 layers"]
        E1["Self-attention"] --> E2["Feed-forward"]
    end
    subgraph DEC["Decoder, 3 layers"]
        D1["Masked self-attention"] --> D2["Cross-attention"] --> D3["Feed-forward"]
    end
    S["English token IDs"] --> SE["Embedding + positional encoding"] --> E1
    T["German token IDs, shifted right"] --> TE["Embedding + positional encoding"] --> D1
    E2 -- "memory: K and V" --> D2
    D3 --> L["Linear layer"] --> P["Softmax over German vocabulary"]
```

Every sublayer has a residual connection and layer normalization. Softmax is applied inside the loss during training.

Positional encoding adds word order to the embeddings (which are first multiplied by √d_model):

$$PE_{(pos,2i)}=\sin\left(\frac{pos}{10000^{2i/d}}\right)\qquad PE_{(pos,2i+1)}=\cos\left(\frac{pos}{10000^{2i/d}}\right)$$

### Scaled dot-product attention

$$\text{Attention}(Q,K,V)=\text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

```mermaid
flowchart LR
    Q["Q"] --> M["Scores: Q times K transposed"]
    K["K"] --> M
    M --> C["Divide by sqrt of d_k"] --> K2["Apply mask"] --> SM["Softmax"] --> O["Weights times V"]
    V["V"] --> O
    O --> OUT["Output"]
```

### Multi-head attention

```mermaid
flowchart LR
    Q["Query"] --> WQ["Linear W_Q"] --> SP["Split into 4 heads"]
    K["Key"] --> WK["Linear W_K"] --> SP
    V["Value"] --> WV["Linear W_V"] --> SP
    SP --> H1["Head 1 attention"] --> CC["Concatenate"]
    SP --> H2["Head 2 attention"] --> CC
    SP --> H3["Head 3 attention"] --> CC
    SP --> H4["Head 4 attention"] --> CC
    CC --> WO["Linear W_O"] --> OUT["Output"]
```

### Padding and causal masks

A 1 means "may attend"; blocked scores are set to −∞ before the softmax. Example decoder input `BOS Hallo Welt PAD` (rows are queries, columns are keys):

```text
     causal             padding           combined (decoder)
  1 0 0 0              1 1 1 0              1 0 0 0
  1 1 0 0     AND      1 1 1 0      =       1 1 0 0
  1 1 1 0              1 1 1 0              1 1 1 0
  1 1 1 1              1 1 1 0              1 1 1 0
```

The causal mask stops a position from seeing future words. The padding mask hides filler tokens. Outputs at PAD positions are ignored by the loss.

### The three kinds of attention

```mermaid
flowchart TB
    subgraph A["Encoder self-attention"]
        X["Encoder states"] -- "Q, K, V" --> A1["Each English token sees all English tokens"]
    end
    subgraph B["Decoder masked self-attention"]
        Y["Decoder states"] -- "Q, K, V" --> B1["Each German token sees itself and earlier ones"]
    end
    subgraph C["Encoder-decoder cross-attention"]
        Y2["Decoder states"] -- "Q" --> C1["German tokens look at the English sentence"]
        Z["Encoder output"] -- "K, V" --> C1
    end
```

### Training and inference

```mermaid
flowchart TB
    subgraph TR["Training: teacher forcing"]
        R["Reference: BOS w1 w2 EOS"] --> IN["Input: BOS w1 w2"]
        R --> TG["Target: w1 w2 EOS"]
        IN --> M1["Transformer"] --> LS["Cross-entropy, PAD ignored"]
        TG --> LS
        LS --> UP["Clip gradients, Adam step"]
    end
    subgraph INF["Inference: greedy decoding"]
        EN["English sentence"] --> ENC2["Encode once"] --> ST["Start with BOS"]
        ST --> NX["Decode and pick the most likely token"]
        NX --> Q{"EOS or max length?"}
        Q -- "no: append token" --> NX
        Q -- "yes" --> DE["German sentence"]
    end
```

## Dataset and preprocessing

- **Source:** [IWSLT/iwslt2017](https://huggingface.co/datasets/IWSLT/iwslt2017), configuration `iwslt2017-en-de` (TED talks).
- **Loading:** the repository relies on a loading script that `datasets` 4.x does not run, so the auto-converted Parquet files (`refs/convert/parquet`) are read with `huggingface_hub` and `pyarrow`.
- **Splits:** the full training split (206,112 pairs, minus any with an empty side), shuffled with seed 42; the official validation (888) and test (8,079) splits are kept whole.
- **Tokenizers:** separate English and German SentencePiece models (up to 8,000 tokens), trained on the training split only. IDs: PAD 0, UNK 1, BOS 2, EOS 3.
- **Long sentences:** truncated to 128 tokens when encoded. BLEU compares against the full reference text.

## Installation (Windows PowerShell)

Requires Python 3.12. Run from the project folder:

```powershell
py -3.12 -m venv .venv
Set-ExecutionPolicy -Scope Process RemoteSigned
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The last command should print `True` on a CUDA machine. `requirements.txt` installs the CUDA 13.0 build of PyTorch. For an older GPU or driver, change both `cu130` entries to `cu126`. Without a GPU the code falls back to CPU, which is much slower.

## Usage

```powershell
python -m data.prepare_data              # download data, train tokenizers
python -m pytest -q                      # tests
python -m training.train --overfit       # sanity check on 8 sentences
python -m training.train                 # full training (15 epochs)
python -m training.evaluate              # test loss and BLEU
python -m inference.translate "I love my family."
python -m visualization.attention_plots  # loss curve and heatmaps
```

All settings are in `config.py`. Use `--batch-size 16` for training if the GPU runs out of memory.

Training saves its state after every epoch. If it is interrupted, run the same command again to continue from the last finished epoch.

## Results

Trained on an NVIDIA GTX 1650 (4 GB), batch size 32, learning rate 3e-4, without mixed precision.

| Metric | Value |
|---|---|
| Best epoch | 15 of 15 |
| Training loss at best epoch | 1.723 |
| Validation loss at best epoch | 1.961 |
| Test loss | 1.943 |
| Test BLEU (SacreBLEU, greedy, 8,079 sentences) | 24.92 |

![Training and validation loss](results/loss_curve.png)

Training and validation loss both fall throughout the 15 epochs. Validation loss is still decreasing at the end, so the model shows no sign of overfitting and might improve with more epochs.

### Held-out examples

These are the first three test pairs, not hand-picked ones.

**1**
- English: Several years ago here at TED, Peter Skillman introduced a design challenge called the marshmallow challenge.
- Reference: Vor einigen Jahren, hier bei TED, stellte Peter Skillman einen Design-Wettbewerb namens "Die Marshmallow-Herausforderung" vor.
- Model: Vor einigen Jahren hier bei TED, Peter Skillaman hat eine Design-Herrow-Anforderung namens Marmmallow-Forschung eingeführt.

**2**
- English: And the idea's pretty simple: Teams of four have to build the tallest free-standing structure out of 20 sticks of spaghetti, one yard of tape, one yard of string and a marshmallow.
- Reference: Die Idee ist ziemlich einfach. Vierer-teams müssen die größtmögliche freistehende Struktur mit 20 Spaghetti, ca. 1m Klebeband, ca. 1m Faden und einem Marshmallow bauen.
- Model: Und die Idee ist ziemlich einfach: Teams von vier müssen die größten, grafischen Strukturen aus 20 Stockwerken Spaghetti, ein Yard voller Klebeband, ein Yard of String und ein Marshmallow bauen.

**3**
- English: The marshmallow has to be on top.
- Reference: Der Marshmallow muss oben drauf sein.
- Model: Die Marshmallow muss oben sein.

These translations mostly keep the meaning and sentence structure. Errors remain in names and rare words, articles and grammar, and some phrases are translated too literally or left in English.

### Attention heatmaps

Weights come from the trained model (layer 3, head 1). Rows are decoder input tokens. A single head of a small model need not show a clean word-to-word alignment.

![Decoder causal self-attention](results/decoder_self_attention.png)

![Encoder-decoder cross-attention](results/cross_attention.png)

## Limitations

- The model is small, and names and rare words are often garbled.
- Training stopped at 15 epochs while validation loss was still improving.
- There is no learning-rate schedule, label smoothing or beam search.
- Decoding recomputes earlier positions at every step (no key/value cache).
- Resuming restarts from the last finished epoch, so a partial epoch is lost.

## Project structure

```text
transformer_translation/
├── config.py            settings and seeding
├── requirements.txt
├── README.md
├── data/                prepare_data.py, tokenizer.py, dataset.py
├── models/              attention.py, positional_encoding.py, encoder.py,
│                        decoder.py, transformer.py
├── training/            train.py, evaluate.py
├── inference/           translate.py
├── visualization/       attention_plots.py
├── tests/               data, model, training and inference tests
├── checkpoints/         best.pt and tokenizers (not in Git)
└── results/             plots, history and metrics
```

## Publishing to GitHub

1. On github.com, create a new repository named `transformer_translation`, set it to **Private**, and do not add a README or `.gitignore`.
2. In the project folder, replacing `YOUR_USERNAME`:

```powershell
git init
git add .
git status        # .venv, checkpoints and data/processed must not be listed
git commit -m "English-to-German Transformer"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/transformer_translation.git
git push -u origin main
```

3. In the repository, open **Settings → Collaborators → Add people** and invite `DagmawiKK`.

### Model checkpoint

`checkpoints/` is not committed, so a fresh clone must run data preparation and training. To share the trained model, note that GitHub rejects ordinary files over 100 MiB. `best.pt` should be about 47 MB, so check its actual size; if it exceeds the limit, use Git LFS. To include it, remove `checkpoints/` from `.gitignore` and add the tokenizer files along with `best.pt`, since the model only works with the tokenizers it was trained with.