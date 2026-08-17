"""Dataset utilities for solar filament segmentation.

The old ``distill`` scripts defined separate train/validation dataset classes
with almost identical code.  This module keeps the useful behavior in one
place:

- images and masks are paired by file name;
- every sample is resized to the configured square image size;
- train samples may receive simple geometric augmentation;
- masks are converted to binary tensors, because the task is foreground
  filament vs. background.

The default normalization follows the original experiments: normalize each
image by its own mean/std.  For final scientific comparison you may want to
switch to fixed train-set statistics in the config, but this default preserves
the behavior of the old code.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Iterable

import torch
from PIL import Image
from PIL import ImageFilter
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _list_image_files(folder: str | Path) -> list[Path]:
    """Return image files in stable order and fail early on wrong paths."""

    root = Path(folder)
    if not root.exists():
        raise FileNotFoundError(f"Image folder does not exist: {root}")

    files = [p for p in root.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES]
    if not files:
        raise FileNotFoundError(f"No image files found in: {root}")
    return sorted(files, key=lambda p: p.name)


class FilamentDataset(Dataset):
    """Paired image/mask dataset for binary filament segmentation."""

    def __init__(
        self,
        image_dir: str | Path,
        mask_dir: str | Path,
        image_size: int = 1024,
        split: str = "train",
        augment: bool = True,
        normalize: str = "per_image",
        mean: float | None = None,
        std: float | None = None,
    ) -> None:
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.image_size = image_size
        self.split = split
        self.augment = augment and split == "train"
        self.normalize = normalize
        self.mean = mean
        self.std = std
        self.images = _list_image_files(self.image_dir)
        self.to_tensor = transforms.ToTensor()

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_path = self.images[idx]
        mask_path = self.mask_dir / image_path.name
        if not mask_path.exists():
            raise FileNotFoundError(f"Mask for {image_path.name} does not exist: {mask_path}")

        image = Image.open(image_path).convert("L")
        mask = Image.open(mask_path).convert("L")

        image = image.resize((self.image_size, self.image_size), Image.BILINEAR)
        mask = mask.resize((self.image_size, self.image_size), Image.NEAREST)

        if self.augment:
            image, mask = self._augment_pair(image, mask)

        image_tensor = self.to_tensor(image).to(torch.float32)
        mask_tensor = self.to_tensor(mask).to(torch.float32)
        mask_tensor = (mask_tensor > 0).float()

        image_tensor = self._normalize(image_tensor)
        return image_tensor, mask_tensor

    def _augment_pair(self, image: Image.Image, mask: Image.Image) -> tuple[Image.Image, Image.Image]:
        """Apply the same random geometry to image and mask."""

        # 1. Low-risk geometry augmentations.
        if random.random() < 0.35: # 上下翻转
            image = image.transpose(Image.FLIP_TOP_BOTTOM)
            mask = mask.transpose(Image.FLIP_TOP_BOTTOM)

        if random.random() < 0.35: # 左右翻转
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.FLIP_LEFT_RIGHT)

        # 2. Optional gaussian blur or sharpening.
        if random.random() < 0.05: # 高斯模糊增强影响很大，要尽可能降低概率和模糊程度
            image = image.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.2, 0.5)))
            # 掩码不能动，因为它是 0-1 的二值图像，不能模糊

        # 3. Optional contrast enhancement.
        if random.random() < 0.15: # 对比度增强影响不大，概率可以稍微高一点
            factor = random.uniform(0.8, 1.2)
            image = transforms.functional.adjust_contrast(image, factor)
            # 掩码不能动，因为它是 0-1 的二值图像，不能增强对比度
            
        
        # 4. Weak arbitrary rotation.
        if random.random() < 0.15: # 太阳是圆的，理论上可以支持任意角度旋转，但实际这么干会导致像素点质量下降
            angle = random.uniform(-15, 15) # 转角度太大会影响图像质量，还是角度小一点为妙

            image = image.rotate(angle, resample=Image.BILINEAR)
            mask = mask.rotate(angle, resample=Image.NEAREST)

        return image, mask

    def _normalize(self, image: torch.Tensor) -> torch.Tensor:
        """Normalize image according to the configured mode."""

        if self.normalize == "none":
            return image
        if self.normalize == "fixed":
            if self.mean is None or self.std is None:
                raise ValueError("fixed normalization requires both mean and std")
            return (image - self.mean) / (self.std + 1e-8)
        if self.normalize == "per_image":
            return (image - image.mean()) / (image.std() + 1e-8)
        raise ValueError(f"Unknown normalization mode: {self.normalize}")


def build_dataloaders(cfg) -> tuple[DataLoader, DataLoader]:
    """Create train and validation loaders from a config object."""

    train_set = FilamentDataset(
        cfg.train_images,
        cfg.train_masks,
        image_size=cfg.image_size,
        split="train",
        augment=cfg.augment_train,
        normalize=cfg.normalize,
        mean=cfg.norm_mean,
        std=cfg.norm_std,
    )
    val_set = FilamentDataset(
        cfg.val_images,
        cfg.val_masks,
        image_size=cfg.image_size,
        split="val",
        augment=False,
        normalize=cfg.normalize,
        mean=cfg.norm_mean,
        std=cfg.norm_std,
    )

    train_loader = DataLoader(
        train_set,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
    )
    return train_loader, val_loader


def collect_image_names(paths: Iterable[Path]) -> list[str]:
    """Small helper used by tests or debug scripts."""

    return [p.name for p in sorted(paths, key=lambda p: p.name)]

