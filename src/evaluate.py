from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

try:
    from dataset import CLASS_NAMES, StanfordBackgroundDataset, read_split_file
    from losses import get_loss
    from metrics import SegmentationMetricMeter
    from model_unet import UNet
except ImportError:
    from src.dataset import CLASS_NAMES, StanfordBackgroundDataset, read_split_file
    from src.losses import get_loss
    from src.metrics import SegmentationMetricMeter
    from src.model_unet import UNet


# =========================
# Configs (edit here first)
# =========================
CHECKPOINT_PATH = Path("checkpoints/best_miou_cedice_051.pth")
SPLIT_FILE = Path("splits/test.txt")
DATA_ROOT = Path("iccv09Data")

MODEL_NAME = "unet"  # extend _build_model when adding more model implementations

IMAGE_SIZE = (256, 256)  # (H, W)
BATCH_SIZE = 8
NUM_WORKERS = 0
NUM_CLASSES = 8
IGNORE_INDEX = 255

LOSS_NAME = "ce_dice"  # "ce" | "dice" | "ce_dice"
DEVICE = "auto"  # "auto" | "cpu" | "cuda"

SAVE_JSON = True
JSON_PATH = Path("outputs/test_metrics_cedice051.json")


def _resolve_device(device_arg: str) -> str:
    if device_arg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device_arg == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available.")
    return device_arg


def _build_model(model_name: str, num_classes: int) -> torch.nn.Module:
    key = model_name.strip().lower()
    if key == "unet":
        return UNet(in_channels=3, num_classes=num_classes)
    raise ValueError(f"Unsupported model: {model_name}")


def evaluate() -> dict:
    device = _resolve_device(DEVICE)

    ids = read_split_file(SPLIT_FILE)
    dataset = StanfordBackgroundDataset(
        data_root=DATA_ROOT,
        split="test",
        image_size=IMAGE_SIZE,
        ignore_index=IGNORE_INDEX,
        num_classes=NUM_CLASSES,
        augment=False,
        ids=ids,
    )
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(device == "cuda"),
    )

    model = _build_model(MODEL_NAME, num_classes=NUM_CLASSES).to(device)
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict)
    model.eval()

    criterion = get_loss(
        loss_name=LOSS_NAME,
        num_classes=NUM_CLASSES,
        ignore_index=IGNORE_INDEX,
    )
    meter = SegmentationMetricMeter(
        num_classes=NUM_CLASSES,
        ignore_index=IGNORE_INDEX,
    )

    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            logits = model(images)
            loss = criterion(logits, masks)
            meter.update(logits, masks, loss=loss, weight=images.shape[0])

    scores = meter.compute()
    class_names = CLASS_NAMES[:NUM_CLASSES]

    return {
        "device": device,
        "model_name": MODEL_NAME,
        "model_class": model.__class__.__name__,
        "checkpoint": str(CHECKPOINT_PATH),
        "split_file": str(SPLIT_FILE),
        "num_test_samples": len(dataset),
        "loss_name": LOSS_NAME,
        "test_loss": None if scores.val_loss is None else float(scores.val_loss),
        "pixel_acc": float(scores.pixel_acc),
        "mean_acc": float(scores.mean_acc),
        "miou": float(scores.miou),
        "fw_iou": float(scores.fw_iou),
        "per_class_iou": {name: float(v) for name, v in zip(class_names, scores.per_class_iou)},
        "per_class_acc": {name: float(v) for name, v in zip(class_names, scores.per_class_acc)},
    }


def main() -> None:
    results = evaluate()

    print(json.dumps(results, ensure_ascii=False, indent=2))
    if SAVE_JSON:
        JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
        JSON_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved metrics to {JSON_PATH}")


if __name__ == "__main__":
    main()
