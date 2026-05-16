from __future__ import annotations

import json
import random
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader

try:
    from dataset import create_dataloaders
    from losses import get_loss
    from metrics import SegmentationMetricMeter
    from model_unet import UNet
except ImportError:
    from src.dataset import create_dataloaders
    from src.losses import get_loss
    from src.metrics import SegmentationMetricMeter
    from src.model_unet import UNet


# =========================
# Configs (edit here first)
# =========================
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DATA_ROOT = "iccv09Data"
SPLITS_DIR = "splits"
CHECKPOINT_DIR = "checkpoints"
OUTPUT_DIR = "outputs"

NUM_CLASSES = 8
IGNORE_INDEX = 255
IMAGE_SIZE = (256, 256)
BATCH_SIZE = 8
NUM_WORKERS = 0

EPOCHS = 80
LEARNING_RATE = 2.5e-4
WEIGHT_DECAY = 1e-4
USE_LR_SCHEDULER = True
LR_SCHEDULER_FACTOR = 0.6
LR_SCHEDULER_PATIENCE = 5
LR_SCHEDULER_MIN_LR = 1e-6

LOSS_NAME = "ce_dice"  # "ce" | "dice" | "ce_dice"
CE_WEIGHT = 0.5
DICE_WEIGHT = 1.0
DICE_SMOOTH = 1e-6

TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15
BUILD_SPLIT_IF_MISSING = True

USE_AMP = True
AMP_DTYPE = "fp16"  # "bf16" or "fp16"
LOG_EVERY = 5
SAVE_EVERY = 0  # 0 means do not save epoch_xxx.pth
SAVE_LAST = False  # whether to save last.pth at training end
SAVE_OPTIMIZER_STATE = False  # False greatly reduces checkpoint size


@dataclass
class EpochLog:
    epoch: int
    lr: float
    train_loss: float
    train_pixel_acc: float
    val_loss: float
    val_pixel_acc: float
    val_mean_acc: float
    val_miou: float
    val_fw_iou: float
    elapsed_sec: float


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_miou: float,
    save_optimizer_state: bool,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": epoch,
        "best_miou": best_miou,
        "model_state_dict": model.state_dict(),
    }
    if save_optimizer_state:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    torch.save(payload, path)


def create_grad_scaler(
    use_amp: bool,
    device: str,
    amp_dtype: torch.dtype,
) -> torch.cuda.amp.GradScaler | torch.amp.GradScaler | None:
    if not (use_amp and device == "cuda"):
        return None
    # GradScaler is mainly needed for float16; for bfloat16 keep it disabled.
    if amp_dtype == torch.bfloat16:
        return None
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=True)
    return torch.cuda.amp.GradScaler(enabled=True)


def amp_autocast_ctx(use_amp: bool, device: str, amp_dtype: torch.dtype):
    if not (use_amp and device == "cuda"):
        return nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", enabled=True, dtype=amp_dtype)
    return torch.cuda.amp.autocast(enabled=True, dtype=amp_dtype)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: str,
    scaler: torch.cuda.amp.GradScaler | torch.amp.GradScaler | None,
    use_amp: bool,
    amp_dtype: torch.dtype,
    ignore_index: int,
    log_every: int,
) -> tuple[float, float]:
    model.train()
    meter = SegmentationMetricMeter(num_classes=NUM_CLASSES, ignore_index=ignore_index)
    running_loss = 0.0
    seen = 0

    for step, (images, masks) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        if use_amp:
            with amp_autocast_ctx(use_amp=use_amp, device=device, amp_dtype=amp_dtype):
                logits = model(images)
                loss = criterion(logits, masks)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
        else:
            logits = model(images)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()

        batch_size = images.shape[0]
        running_loss += float(loss.item()) * batch_size
        seen += batch_size
        meter.update(pred_or_logits=logits, target=masks, loss=loss, weight=batch_size)

        if log_every > 0 and step % log_every == 0:
            print(
                f"  [train] step {step:04d}/{len(loader):04d} "
                f"loss={float(loss.item()):.4f}"
            )

    train_loss = running_loss / max(seen, 1)
    train_scores = meter.compute()
    return train_loss, train_scores.pixel_acc


@torch.no_grad()
def validate_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: str,
    ignore_index: int,
) -> tuple[float, float, float, float, float]:
    model.eval()
    meter = SegmentationMetricMeter(num_classes=NUM_CLASSES, ignore_index=ignore_index)

    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, masks)
        meter.update(pred_or_logits=logits, target=masks, loss=loss, weight=images.shape[0])

    scores = meter.compute()
    return (
        float(scores.val_loss if scores.val_loss is not None else 0.0),
        float(scores.pixel_acc),
        float(scores.mean_acc),
        float(scores.miou),
        float(scores.fw_iou),
    )


def main() -> None:
    set_seed(SEED)
    if AMP_DTYPE.lower() not in {"bf16", "fp16"}:
        raise ValueError(f"AMP_DTYPE must be 'bf16' or 'fp16', got: {AMP_DTYPE}")

    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    Path(CHECKPOINT_DIR).mkdir(parents=True, exist_ok=True)

    loaders = create_dataloaders(
        data_root=DATA_ROOT,
        splits_dir=SPLITS_DIR,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        ignore_index=IGNORE_INDEX,
        seed=SEED,
        train_ratio=TRAIN_RATIO,
        val_ratio=VAL_RATIO,
        test_ratio=TEST_RATIO,
        build_if_missing=BUILD_SPLIT_IF_MISSING,
    )
    train_loader = loaders["train"]
    val_loader = loaders["val"]

    model = UNet(in_channels=3, num_classes=NUM_CLASSES).to(DEVICE)
    criterion = get_loss(
        loss_name=LOSS_NAME,
        num_classes=NUM_CLASSES,
        ignore_index=IGNORE_INDEX,
        ce_weight=CE_WEIGHT,
        dice_weight=DICE_WEIGHT,
        smooth=DICE_SMOOTH,
    )
    optimizer = Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=LR_SCHEDULER_FACTOR,
            patience=LR_SCHEDULER_PATIENCE,
            min_lr=LR_SCHEDULER_MIN_LR,
        )
        if USE_LR_SCHEDULER
        else None
    )
    amp_dtype = torch.bfloat16 if AMP_DTYPE.lower() == "bf16" else torch.float16
    scaler = create_grad_scaler(use_amp=USE_AMP, device=DEVICE, amp_dtype=amp_dtype)

    history: list[EpochLog] = []
    best_miou = -1.0

    print(
        "Start training:",
        f"device={DEVICE}",
        f"epochs={EPOCHS}",
        f"loss={LOSS_NAME}",
        f"batch_size={BATCH_SIZE}",
    )

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        train_loss, train_pixel_acc = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=DEVICE,
            scaler=scaler,
            use_amp=USE_AMP and DEVICE == "cuda",
            amp_dtype=amp_dtype,
            ignore_index=IGNORE_INDEX,
            log_every=LOG_EVERY,
        )
        val_loss, val_pixel_acc, val_mean_acc, val_miou, val_fw_iou = validate_one_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=DEVICE,
            ignore_index=IGNORE_INDEX,
        )
        if scheduler is not None:
            scheduler.step(val_miou)
        elapsed = time.time() - t0

        record = EpochLog(
            epoch=epoch,
            lr=float(optimizer.param_groups[0]["lr"]),
            train_loss=train_loss,
            train_pixel_acc=train_pixel_acc,
            val_loss=val_loss,
            val_pixel_acc=val_pixel_acc,
            val_mean_acc=val_mean_acc,
            val_miou=val_miou,
            val_fw_iou=val_fw_iou,
            elapsed_sec=elapsed,
        )
        history.append(record)

        print(
            f"[Epoch {epoch:03d}/{EPOCHS:03d}] "
            f"train_loss={train_loss:.4f} train_acc={train_pixel_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_pixel_acc:.4f} "
            f"val_macc={val_mean_acc:.4f} val_miou={val_miou:.4f} "
            f"val_fw_iou={val_fw_iou:.4f} time={elapsed:.1f}s"
        )

        if val_miou > best_miou:
            best_miou = val_miou
            save_checkpoint(
                path=Path(CHECKPOINT_DIR) / "best_miou_cedice_051.pth",
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                best_miou=best_miou,
                save_optimizer_state=SAVE_OPTIMIZER_STATE,
            )

        if SAVE_EVERY > 0 and epoch % SAVE_EVERY == 0:
            save_checkpoint(
                path=Path(CHECKPOINT_DIR) / f"epoch_{epoch:03d}.pth",
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                best_miou=best_miou,
                save_optimizer_state=SAVE_OPTIMIZER_STATE,
            )

    if SAVE_LAST:
        save_checkpoint(
            path=Path(CHECKPOINT_DIR) / "last.pth",
            model=model,
            optimizer=optimizer,
            epoch=EPOCHS,
            best_miou=best_miou,
            save_optimizer_state=SAVE_OPTIMIZER_STATE,
        )

    history_path = Path(OUTPUT_DIR) / "train_history_cedice_051.json"
    history_json = [asdict(item) for item in history]
    history_path.write_text(
        json.dumps(
            {
                "config": {
                    "seed": SEED,
                    "device": DEVICE,
                    "data_root": DATA_ROOT,
                    "splits_dir": SPLITS_DIR,
                    "num_classes": NUM_CLASSES,
                    "ignore_index": IGNORE_INDEX,
                    "image_size": list(IMAGE_SIZE),
                    "batch_size": BATCH_SIZE,
                    "num_workers": NUM_WORKERS,
                    "epochs": EPOCHS,
                    "learning_rate": LEARNING_RATE,
                    "weight_decay": WEIGHT_DECAY,
                    "use_lr_scheduler": USE_LR_SCHEDULER,
                    "lr_scheduler_factor": LR_SCHEDULER_FACTOR,
                    "lr_scheduler_patience": LR_SCHEDULER_PATIENCE,
                    "lr_scheduler_min_lr": LR_SCHEDULER_MIN_LR,
                    "loss_name": LOSS_NAME,
                    "use_amp": USE_AMP,
                    "amp_dtype": AMP_DTYPE,
                    "ce_weight": CE_WEIGHT,
                    "dice_weight": DICE_WEIGHT,
                    "dice_smooth": DICE_SMOOTH,
                },
                "best_val_miou": best_miou,
                "history": history_json,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Training done. Best val mIoU={best_miou:.4f}")
    print(f"Saved history -> {history_path}")
    print(f"Saved checkpoints -> {Path(CHECKPOINT_DIR).resolve()}")


if __name__ == "__main__":
    main()
