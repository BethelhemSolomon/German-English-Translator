"""Loss curve and attention heatmaps from the trained model.

Run from the project root:
    python -m visualization.attention_plots
    python -m visualization.attention_plots --sentence "We love music." --layer 2 --head 3
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")  # save files without opening windows
import matplotlib.pyplot as plt
import torch

from config import Config
from data.tokenizer import encode
from inference.translate import load_translator
from training.evaluate import greedy_decode


def plot_loss(history: list[dict], path) -> None:
    epochs = [row["epoch"] for row in history]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(epochs, [row["train_loss"] for row in history], marker="o", label="Training")
    ax.plot(epochs, [row["val_loss"] for row in history], marker="o", label="Validation")
    ax.set(xlabel="Epoch", ylabel="Cross-entropy per token",
           title="Training vs. validation loss")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def get_attention(model, cfg, src_sp, tgt_sp, sentence: str, layer: int, head: int):
    """Translate one sentence and return the tokens and real attention weights.

    layer and head count from 1. S = source length, T = decoder input length.
    Returns src_tokens, tgt_tokens, self weights [T, T], cross weights [T, S].
    """
    model.eval()
    src = torch.tensor([encode(src_sp, sentence, cfg.max_len)], device=cfg.device)
    output = greedy_decode(model, src, cfg)[0]
    tgt = torch.tensor([[cfg.bos_id] + output], device=cfg.device)  # decoder input
    memory, src_mask, _ = model.encode(src)
    _, self_weights, cross_weights = model.decode(tgt, memory, src_mask)
    return (
        [src_sp.id_to_piece(i) for i in src[0].tolist()],
        [tgt_sp.id_to_piece(i) for i in tgt[0].tolist()],
        self_weights[layer - 1][0, head - 1].cpu(),
        cross_weights[layer - 1][0, head - 1].cpu(),
    )


def plot_heatmap(weights, x_tokens, y_tokens, x_label, title, path) -> None:
    """Rows are decoder queries, columns are the keys they attend to."""
    size = (max(6, 0.45 * len(x_tokens) + 2), max(5, 0.4 * len(y_tokens) + 2))
    fig, ax = plt.subplots(figsize=size)
    image = ax.imshow(weights, cmap="viridis", vmin=0)
    ax.set_xticks(range(len(x_tokens)), x_tokens, rotation=90)
    ax.set_yticks(range(len(y_tokens)), y_tokens)
    ax.set(xlabel=x_label, ylabel="Decoder input token (query)", title=title)
    fig.colorbar(image, ax=ax, label="Attention weight")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sentence", default="The marshmallow has to be on top.")
    parser.add_argument("--layer", type=int, help="1-based; default is the last layer")
    parser.add_argument("--head", type=int, default=1, help="1-based")
    args = parser.parse_args()

    model, cfg, src_sp, tgt_sp = load_translator()
    layer = cfg.num_decoder_layers if args.layer is None else args.layer
    if not (1 <= layer <= cfg.num_decoder_layers and 1 <= args.head <= cfg.num_heads):
        parser.error(f"layer must be 1-{cfg.num_decoder_layers}, head 1-{cfg.num_heads}")
    cfg.results_dir.mkdir(parents=True, exist_ok=True)

    history = json.loads((cfg.results_dir / "history.json").read_text())
    plot_loss(history, cfg.results_dir / "loss_curve.png")

    src_tokens, tgt_tokens, self_w, cross_w = get_attention(
        model, cfg, src_sp, tgt_sp, args.sentence, layer, args.head)
    where = f"layer {layer}, head {args.head}"
    plot_heatmap(self_w, tgt_tokens, tgt_tokens, "Decoder input token (key)",
                 f"Decoder causal self-attention ({where})",
                 cfg.results_dir / "decoder_self_attention.png")
    plot_heatmap(cross_w, src_tokens, tgt_tokens, "Source token (key)",
                 f"Encoder-decoder cross-attention ({where})",
                 cfg.results_dir / "cross_attention.png")
    print(f"Saved 3 plots to {cfg.results_dir}")


if __name__ == "__main__":
    main()
