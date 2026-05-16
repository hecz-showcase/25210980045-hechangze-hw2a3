from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import torch


DEFAULT_NUM_CLASSES = 8
DEFAULT_IGNORE_INDEX = 255


def _build_confusion_matrix(
    pred: torch.Tensor,
    target: torch.Tensor,
    num_classes: int,
    ignore_index: int,
) -> torch.Tensor:
    # pred/target: [B, H, W], int labels
    if pred.shape != target.shape:
        raise ValueError(
            f"pred and target must have same shape, got {tuple(pred.shape)} vs {tuple(target.shape)}"
        )

    pred = pred.reshape(-1).to(torch.long)
    target = target.reshape(-1).to(torch.long)
    valid = target != ignore_index

    pred = pred[valid]
    target = target[valid]
    if pred.numel() == 0:
        return torch.zeros((num_classes, num_classes), dtype=torch.long)

    if ((target < 0) | (target >= num_classes)).any():
        bad = int(target[((target < 0) | (target >= num_classes))][0].item())
        raise ValueError(f"target has out-of-range class id {bad}")
    if ((pred < 0) | (pred >= num_classes)).any():
        bad = int(pred[((pred < 0) | (pred >= num_classes))][0].item())
        raise ValueError(f"pred has out-of-range class id {bad}")

    bins = target * num_classes + pred
    hist = torch.bincount(bins, minlength=num_classes * num_classes)
    return hist.reshape(num_classes, num_classes)


@dataclass
class SegmentationScores:
    val_loss: Optional[float]
    pixel_acc: float
    mean_acc: float
    miou: float
    fw_iou: float
    per_class_iou: List[float]
    per_class_acc: List[float]


class SegmentationMetricMeter:
    """Running segmentation metrics from confusion matrix (supports ignore_index)."""

    def __init__(
        self,
        num_classes: int = DEFAULT_NUM_CLASSES,
        ignore_index: int = DEFAULT_IGNORE_INDEX,
    ) -> None:
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.confmat = torch.zeros((num_classes, num_classes), dtype=torch.long)
        self.loss_sum = 0.0
        self.loss_weight = 0

    def reset(self) -> None:
        self.confmat.zero_()
        self.loss_sum = 0.0
        self.loss_weight = 0

    def update(
        self,
        pred_or_logits: torch.Tensor,
        target: torch.Tensor,
        loss: Optional[torch.Tensor | float] = None,
        weight: Optional[int] = None,
    ) -> None:
        # pred_or_logits: [B, C, H, W] logits or [B, H, W] predicted labels
        if pred_or_logits.ndim == 4:
            pred = pred_or_logits.argmax(dim=1)
        elif pred_or_logits.ndim == 3:
            pred = pred_or_logits
        else:
            raise ValueError(
                f"pred_or_logits must be [B,C,H,W] or [B,H,W], got {tuple(pred_or_logits.shape)}"
            )
        if target.ndim != 3:
            raise ValueError(f"target must be [B,H,W], got {tuple(target.shape)}")

        batch_conf = _build_confusion_matrix(
            pred=pred.detach().cpu(),
            target=target.detach().cpu(),
            num_classes=self.num_classes,
            ignore_index=self.ignore_index,
        )
        self.confmat += batch_conf

        if loss is not None:
            loss_value = float(loss.item()) if isinstance(loss, torch.Tensor) else float(loss)
            batch_weight = int(weight) if weight is not None else int(target.shape[0])
            if batch_weight <= 0:
                raise ValueError(f"weight must be positive, got {batch_weight}")
            self.loss_sum += loss_value * batch_weight
            self.loss_weight += batch_weight

    def compute(self) -> SegmentationScores:
        cm = self.confmat.to(torch.float64)

        tp = torch.diag(cm)
        gt = cm.sum(dim=1)  # row sum: ground-truth pixels per class
        pred = cm.sum(dim=0)  # col sum: predicted pixels per class
        total = gt.sum()

        eps = 1e-12
        pixel_acc = (tp.sum() / (total + eps)).item()

        class_acc = tp / (gt + eps)
        valid_gt = gt > 0
        mean_acc = class_acc[valid_gt].mean().item() if valid_gt.any() else 0.0

        union = gt + pred - tp
        class_iou = tp / (union + eps)
        valid_union = union > 0
        miou = class_iou[valid_union].mean().item() if valid_union.any() else 0.0

        freq = gt / (total + eps)
        fw_iou = (freq[valid_union] * class_iou[valid_union]).sum().item() if valid_union.any() else 0.0

        per_class_iou = [
            class_iou[i].item() if valid_union[i] else float("nan")
            for i in range(self.num_classes)
        ]
        per_class_acc = [
            class_acc[i].item() if valid_gt[i] else float("nan")
            for i in range(self.num_classes)
        ]

        val_loss = (self.loss_sum / self.loss_weight) if self.loss_weight > 0 else None

        return SegmentationScores(
            val_loss=val_loss,
            pixel_acc=pixel_acc,
            mean_acc=mean_acc,
            miou=miou,
            fw_iou=fw_iou,
            per_class_iou=per_class_iou,
            per_class_acc=per_class_acc,
        )

    def summary_dict(self) -> Dict[str, float]:
        scores = self.compute()
        result: Dict[str, float] = {
            "pixel_acc": scores.pixel_acc,
            "mean_acc": scores.mean_acc,
            "miou": scores.miou,
            "fw_iou": scores.fw_iou,
        }
        if scores.val_loss is not None:
            result["val_loss"] = scores.val_loss
        for i, v in enumerate(scores.per_class_iou):
            result[f"class_{i}_iou"] = v
        for i, v in enumerate(scores.per_class_acc):
            result[f"class_{i}_acc"] = v
        return result


def batch_pixel_accuracy(
    pred_or_logits: torch.Tensor,
    target: torch.Tensor,
    ignore_index: int = DEFAULT_IGNORE_INDEX,
) -> float:
    if pred_or_logits.ndim == 4:
        pred = pred_or_logits.argmax(dim=1)
    elif pred_or_logits.ndim == 3:
        pred = pred_or_logits
    else:
        raise ValueError("pred_or_logits must be [B,C,H,W] or [B,H,W]")

    valid = target != ignore_index
    if valid.sum() == 0:
        return 0.0
    correct = (pred == target) & valid
    return (correct.sum().float() / valid.sum().float()).item()
