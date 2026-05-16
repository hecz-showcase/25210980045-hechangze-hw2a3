from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =========================
# Configs (edit here first)
# =========================
HISTORY_PATH = "outputs/train_history_cedice_051.json"
FIGURE_DIR = "outputs/figures_cedice051"

LOSS_FIG_NAME = "loss_curves.png"
METRIC_FIG_NAME = "val_metrics_curves.png"
COMBINED_FIG_NAME = "training_summary.png"

FIG_DPI = 160
PLOT_STYLE = "default"  # e.g. "default", "ggplot", "seaborn-v0_8"


def _load_history(history_path: str | Path) -> list[dict]:
    path = Path(history_path)
    if not path.exists():
        raise FileNotFoundError(f"History file not found: {path}")

    payload = json.loads(path.read_text(encoding="utf-8"))
    history = payload.get("history", None)
    if not isinstance(history, list) or len(history) == 0:
        raise RuntimeError(f"Invalid or empty history in: {path}")
    return history


def main() -> None:
    plt.style.use(PLOT_STYLE)
    history = _load_history(HISTORY_PATH)

    epochs = [int(row["epoch"]) for row in history]
    train_loss = [float(row["train_loss"]) for row in history]
    val_loss = [float(row["val_loss"]) for row in history]

    val_acc = [float(row["val_pixel_acc"]) for row in history]
    val_mean_acc = [float(row["val_mean_acc"]) for row in history]
    val_miou = [float(row["val_miou"]) for row in history]

    figure_dir = Path(FIGURE_DIR)
    figure_dir.mkdir(parents=True, exist_ok=True)

    # 1) train/val loss curves
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_loss, marker="o", linewidth=1.8, label="Train Loss")
    plt.plot(epochs, val_loss, marker="s", linewidth=1.8, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    loss_path = figure_dir / LOSS_FIG_NAME
    plt.savefig(loss_path, dpi=FIG_DPI)
    plt.close()

    # 2) validation metrics curves (Accuracy + mIoU)
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, val_acc, marker="o", linewidth=1.8, label="Val Pixel Accuracy")
    plt.plot(epochs, val_mean_acc, marker="^", linewidth=1.8, label="Val Mean Accuracy")
    plt.plot(epochs, val_miou, marker="s", linewidth=1.8, label="Val mIoU")
    plt.xlabel("Epoch")
    plt.ylabel("Score")
    plt.title("Validation Metrics")
    plt.ylim(0.0, 1.0)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    metric_path = figure_dir / METRIC_FIG_NAME
    plt.savefig(metric_path, dpi=FIG_DPI)
    plt.close()

    # 3) one combined figure (easy for report insertion)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    axes[0].plot(epochs, train_loss, marker="o", linewidth=1.6, label="Train Loss")
    axes[0].plot(epochs, val_loss, marker="s", linewidth=1.6, label="Val Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss Curves")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, val_acc, marker="o", linewidth=1.6, label="Val Pixel Acc")
    axes[1].plot(epochs, val_miou, marker="s", linewidth=1.6, label="Val mIoU")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_title("Validation Curves")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    combined_path = figure_dir / COMBINED_FIG_NAME
    plt.savefig(combined_path, dpi=FIG_DPI)
    plt.close(fig)

    print(f"Saved: {loss_path}")
    print(f"Saved: {metric_path}")
    print(f"Saved: {combined_path}")


if __name__ == "__main__":
    main()
