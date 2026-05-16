from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF


CLASS_NAMES: List[str] = [
    "sky",
    "tree",
    "road",
    "grass",
    "water",
    "building",
    "mountain",
    "foreground_object",
]
NUM_CLASSES = len(CLASS_NAMES)

# Quick defaults (edit here first)
DEFAULT_DATA_ROOT = "iccv09Data"
DEFAULT_SPLITS_DIR = "splits"
DEFAULT_IMAGE_SIZE = (256, 256)
DEFAULT_BATCH_SIZE = 4
DEFAULT_NUM_WORKERS = 4
DEFAULT_IGNORE_INDEX = 255
DEFAULT_SEED = 42
DEFAULT_TRAIN_RATIO = 0.7
DEFAULT_VAL_RATIO = 0.15
DEFAULT_TEST_RATIO = 0.15


def _collect_valid_ids(data_root: Path) -> List[str]:
    images_dir = data_root / "images"
    labels_dir = data_root / "labels"
    if not images_dir.exists() or not labels_dir.exists():
        raise FileNotFoundError(
            f"Expected {images_dir} and {labels_dir} to exist."
        )

    image_ids = {p.stem for p in images_dir.glob("*.jpg")}
    label_ids = {p.name.replace(".regions.txt", "") for p in labels_dir.glob("*.regions.txt")}
    common_ids = sorted(image_ids & label_ids)

    if not common_ids:
        raise RuntimeError("No matched image/regions label pairs found.")
    return common_ids


def build_splits(
    data_root: str | Path,
    splits_dir: str | Path,
    train_ratio: float = DEFAULT_TRAIN_RATIO,
    val_ratio: float = DEFAULT_VAL_RATIO,
    test_ratio: float = DEFAULT_TEST_RATIO,
    seed: int = DEFAULT_SEED,
    overwrite: bool = False,
) -> Dict[str, List[str]]:
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    data_root = Path(data_root)
    splits_dir = Path(splits_dir)
    splits_dir.mkdir(parents=True, exist_ok=True)

    split_paths = {
        "train": splits_dir / "train.txt",
        "val": splits_dir / "val.txt",
        "test": splits_dir / "test.txt",
    }
    if not overwrite and all(p.exists() for p in split_paths.values()):
        return {k: read_split_file(v) for k, v in split_paths.items()}

    ids = _collect_valid_ids(data_root)
    rng = random.Random(seed)
    rng.shuffle(ids)

    n = len(ids)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    n_test = n - n_train - n_val

    train_ids = ids[:n_train]
    val_ids = ids[n_train : n_train + n_val]
    test_ids = ids[n_train + n_val : n_train + n_val + n_test]

    split_map = {"train": train_ids, "val": val_ids, "test": test_ids}
    for split_name, split_ids in split_map.items():
        split_file = split_paths[split_name]
        split_file.write_text("\n".join(split_ids) + "\n", encoding="utf-8")

    return split_map


def read_split_file(path: str | Path) -> List[str]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Split file not found: {path}")
    ids = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not ids:
        raise RuntimeError(f"Split file is empty: {path}")
    return ids


def _infer_label_offset(
    labels_dir: Path, sample_ids: Sequence[str], max_samples: int = 20
) -> int:
    min_non_negative = None
    for image_id in sample_ids[:max_samples]:
        mask = np.loadtxt(labels_dir / f"{image_id}.regions.txt", dtype=np.int64)
        valid = mask[mask >= 0]
        if valid.size == 0:
            continue
        local_min = int(valid.min())
        if min_non_negative is None or local_min < min_non_negative:
            min_non_negative = local_min
            if min_non_negative == 0:
                break
    if min_non_negative is None:
        return 0
    if min_non_negative == 0:
        return 0
    if min_non_negative == 1:
        return 1
    raise ValueError(
        f"Unexpected non-negative label minimum: {min_non_negative}. "
        "Expected 0-based or 1-based class ids."
    )


class StanfordBackgroundDataset(Dataset):
    def __init__(
        self,
        data_root: str | Path,
        split: str,
        splits_dir: str | Path = DEFAULT_SPLITS_DIR,
        image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
        ignore_index: int = DEFAULT_IGNORE_INDEX,
        num_classes: int = NUM_CLASSES,
        augment: bool = False,
        ids: Sequence[str] | None = None,
    ) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be one of: train, val, test")

        self.data_root = Path(data_root)
        self.images_dir = self.data_root / "images"
        self.labels_dir = self.data_root / "labels"
        self.split = split
        self.image_size = image_size
        self.ignore_index = ignore_index
        self.num_classes = num_classes
        self.augment = augment

        if ids is None:
            split_file = Path(splits_dir) / f"{split}.txt"
            self.ids = read_split_file(split_file)
        else:
            self.ids = list(ids)
            if not self.ids:
                raise RuntimeError("Provided ids list is empty.")

        self.label_offset = _infer_label_offset(self.labels_dir, self.ids)

    def __len__(self) -> int:
        return len(self.ids)

    def _load_pair(self, image_id: str) -> Tuple[Image.Image, np.ndarray]:
        image_path = self.images_dir / f"{image_id}.jpg"
        label_path = self.labels_dir / f"{image_id}.regions.txt"
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        if not label_path.exists():
            raise FileNotFoundError(f"Region label not found: {label_path}")

        image = Image.open(image_path).convert("RGB")
        mask = np.loadtxt(label_path, dtype=np.int64)
        return image, mask

    def _prepare_mask(self, mask: np.ndarray) -> np.ndarray:
        unknown = mask < 0
        if self.label_offset != 0:
            mask = mask.copy()
            valid = ~unknown
            mask[valid] -= self.label_offset

        if np.any((mask >= self.num_classes) & (~unknown)):
            bad_value = int(mask[(mask >= self.num_classes) & (~unknown)][0])
            raise ValueError(
                f"Found out-of-range class id {bad_value}. "
                f"Expected class ids in [0, {self.num_classes - 1}] plus unknown (<0)."
            )

        mask = mask.copy()
        mask[unknown] = self.ignore_index
        return mask

    def _resize_mask(self, mask: np.ndarray) -> torch.Tensor:
        mask = np.ascontiguousarray(mask)
        mask_t = torch.from_numpy(mask).float().unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
        mask_t = F.interpolate(mask_t, size=self.image_size, mode="nearest")
        return mask_t.squeeze(0).squeeze(0).long()  # [H,W]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        image_id = self.ids[idx]
        image, mask = self._load_pair(image_id)
        mask = self._prepare_mask(mask)

        if self.augment and self.split == "train":
            if random.random() < 0.5:
                image = TF.hflip(image)
                mask = np.fliplr(mask).copy()

        image = TF.resize(
            image,
            size=self.image_size,
            interpolation=InterpolationMode.BILINEAR,
            antialias=True,
        )
        image_t = TF.to_tensor(image)  # [3,H,W], float in [0,1]
        mask_t = self._resize_mask(mask)
        return image_t, mask_t


def create_dataloaders(
    data_root: str | Path,
    splits_dir: str | Path = DEFAULT_SPLITS_DIR,
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    num_workers: int = DEFAULT_NUM_WORKERS,
    ignore_index: int = DEFAULT_IGNORE_INDEX,
    seed: int = DEFAULT_SEED,
    train_ratio: float = DEFAULT_TRAIN_RATIO,
    val_ratio: float = DEFAULT_VAL_RATIO,
    test_ratio: float = DEFAULT_TEST_RATIO,
    build_if_missing: bool = True,
) -> Dict[str, DataLoader]:
    splits_dir = Path(splits_dir)
    split_files = [splits_dir / "train.txt", splits_dir / "val.txt", splits_dir / "test.txt"]
    if build_if_missing and not all(p.exists() for p in split_files):
        build_splits(
            data_root=data_root,
            splits_dir=splits_dir,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=seed,
            overwrite=False,
        )

    train_ds = StanfordBackgroundDataset(
        data_root=data_root,
        split="train",
        splits_dir=splits_dir,
        image_size=image_size,
        ignore_index=ignore_index,
        augment=True,
    )
    val_ds = StanfordBackgroundDataset(
        data_root=data_root,
        split="val",
        splits_dir=splits_dir,
        image_size=image_size,
        ignore_index=ignore_index,
        augment=False,
    )
    test_ds = StanfordBackgroundDataset(
        data_root=data_root,
        split="test",
        splits_dir=splits_dir,
        image_size=image_size,
        ignore_index=ignore_index,
        augment=False,
    )

    loaders = {
        "train": DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        ),
        "val": DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        ),
        "test": DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        ),
    }
    return loaders


def _main() -> None:
    split_map = build_splits(
        data_root=DEFAULT_DATA_ROOT,
        splits_dir=DEFAULT_SPLITS_DIR,
        train_ratio=DEFAULT_TRAIN_RATIO,
        val_ratio=DEFAULT_VAL_RATIO,
        test_ratio=DEFAULT_TEST_RATIO,
        seed=DEFAULT_SEED,
        overwrite=False,
    )
    print(
        "Created splits:",
        {k: len(v) for k, v in split_map.items()},
        f"-> {Path(DEFAULT_SPLITS_DIR).resolve()}",
    )

    loaders = create_dataloaders(
        data_root=DEFAULT_DATA_ROOT,
        splits_dir=DEFAULT_SPLITS_DIR,
        image_size=DEFAULT_IMAGE_SIZE,
        batch_size=DEFAULT_BATCH_SIZE,
        num_workers=DEFAULT_NUM_WORKERS,
        ignore_index=DEFAULT_IGNORE_INDEX,
        seed=DEFAULT_SEED,
        train_ratio=DEFAULT_TRAIN_RATIO,
        val_ratio=DEFAULT_VAL_RATIO,
        test_ratio=DEFAULT_TEST_RATIO,
        build_if_missing=False,
    )
    batch = next(iter(loaders["train"]))
    images, masks = batch
    print(
        "Train batch:",
        f"images={tuple(images.shape)}",
        f"masks={tuple(masks.shape)}",
        f"ignore_index={DEFAULT_IGNORE_INDEX}",
    )


if __name__ == "__main__":
    _main()
