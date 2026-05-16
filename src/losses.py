from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


DEFAULT_NUM_CLASSES = 8
DEFAULT_IGNORE_INDEX = 255
DEFAULT_DICE_SMOOTH = 1e-6
DEFAULT_CE_WEIGHT = 1.0
DEFAULT_DICE_WEIGHT = 1.0


class DiceLoss(nn.Module):
    def __init__(
        self,
        num_classes: int = DEFAULT_NUM_CLASSES,
        ignore_index: int = DEFAULT_IGNORE_INDEX,
        smooth: float = DEFAULT_DICE_SMOOTH,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # logits: [B, C, H, W], target: [B, H, W]
        if logits.ndim != 4:
            raise ValueError(f"logits must be 4D [B,C,H,W], got shape={tuple(logits.shape)}")
        if target.ndim != 3:
            raise ValueError(f"target must be 3D [B,H,W], got shape={tuple(target.shape)}")
        if logits.shape[0] != target.shape[0] or logits.shape[2:] != target.shape[1:]:
            raise ValueError("logits and target spatial/batch dimensions do not match")
        if logits.shape[1] != self.num_classes:
            raise ValueError(
                f"logits channel={logits.shape[1]} but num_classes={self.num_classes}"
            )

        probs = F.softmax(logits, dim=1)  # [B, C, H, W]

        valid_mask = target != self.ignore_index  # [B, H, W]
        if valid_mask.sum() == 0:
            return logits.new_tensor(0.0)

        target_safe = target.clone()
        target_safe[~valid_mask] = 0
        target_one_hot = F.one_hot(target_safe, num_classes=self.num_classes)  # [B,H,W,C]
        target_one_hot = target_one_hot.permute(0, 3, 1, 2).to(dtype=probs.dtype)  # [B,C,H,W]

        valid_mask = valid_mask.unsqueeze(1).to(dtype=probs.dtype)  # [B,1,H,W]
        probs = probs * valid_mask
        target_one_hot = target_one_hot * valid_mask

        intersection = (probs * target_one_hot).sum(dim=(0, 2, 3))  # [C]
        probs_sum = probs.sum(dim=(0, 2, 3))  # [C]
        target_sum = target_one_hot.sum(dim=(0, 2, 3))  # [C]

        dice_per_class = (2.0 * intersection + self.smooth) / (
            probs_sum + target_sum + self.smooth
        )

        class_present = target_sum > 0
        if class_present.any():
            dice = dice_per_class[class_present].mean()
        else:
            dice = dice_per_class.mean()
        return 1.0 - dice


class CEDiceLoss(nn.Module):
    def __init__(
        self,
        num_classes: int = DEFAULT_NUM_CLASSES,
        ignore_index: int = DEFAULT_IGNORE_INDEX,
        ce_weight: float = DEFAULT_CE_WEIGHT,
        dice_weight: float = DEFAULT_DICE_WEIGHT,
        smooth: float = DEFAULT_DICE_SMOOTH,
    ) -> None:
        super().__init__()
        self.ce = nn.CrossEntropyLoss(ignore_index=ignore_index)
        self.dice = DiceLoss(
            num_classes=num_classes,
            ignore_index=ignore_index,
            smooth=smooth,
        )
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce_loss = self.ce(logits, target)
        dice_loss = self.dice(logits, target)
        return self.ce_weight * ce_loss + self.dice_weight * dice_loss


def get_loss(
    loss_name: str,
    num_classes: int = DEFAULT_NUM_CLASSES,
    ignore_index: int = DEFAULT_IGNORE_INDEX,
    ce_weight: float = DEFAULT_CE_WEIGHT,
    dice_weight: float = DEFAULT_DICE_WEIGHT,
    smooth: float = DEFAULT_DICE_SMOOTH,
) -> nn.Module:
    key = loss_name.lower().strip()
    if key in {"ce", "cross_entropy", "cross-entropy"}:
        return nn.CrossEntropyLoss(ignore_index=ignore_index)
    if key in {"dice", "dice_loss"}:
        return DiceLoss(
            num_classes=num_classes,
            ignore_index=ignore_index,
            smooth=smooth,
        )
    if key in {"ce_dice", "ce+dice", "cross_entropy+dice", "cross-entropy+dice"}:
        return CEDiceLoss(
            num_classes=num_classes,
            ignore_index=ignore_index,
            ce_weight=ce_weight,
            dice_weight=dice_weight,
            smooth=smooth,
        )
    raise ValueError(f"Unsupported loss name: {loss_name}")
