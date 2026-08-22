"""Unlabeled solar-image dataset for restoration pretraining.

Each sample is built from one clean grayscale image.  A lightly corrupted copy
is used as the model input and the clean image is the reconstruction target.
Validation corruptions are deterministic so validation losses remain comparable
between epochs.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import functional as TF
from PIL import Image

from .filament_dataset import _list_image_files


def _sample_uniform(bounds: tuple[float, float] | list[float], generator: torch.Generator | None) -> float:
    low, high = float(bounds[0]), float(bounds[1])
    return low + (high - low) * torch.rand((), generator=generator).item()


def _sample_int(low: int, high: int, generator: torch.Generator | None) -> int:
    """Sample from the inclusive integer interval ``[low, high]``."""

    if high <= low:
        return low
    return int(torch.randint(low, high + 1, (), generator=generator).item())


def _event(probability: float, generator: torch.Generator | None) -> bool:
    return probability > 0.0 and torch.rand((), generator=generator).item() < probability


class MambaRestorationDataset(Dataset):
    """Build ``(corrupted, clean)`` pairs from unlabeled solar images.

    Normalization statistics are always calculated from the clean target and
    then applied to both tensors.  This is important: separately normalizing
    the corrupted tensor would erase brightness and contrast corruptions.
    """

    def __init__(
        self,
        image_dir: str | Path,
        image_size: int = 1024,
        crop_size: int | None = 512,
        split: str = "train",
        normalize: str = "per_image",
        mean: float | None = None,
        std: float | None = None,
        seed: int = 42,
        blur_prob: float = 0.5,
        blur_sigma: tuple[float, float] | list[float] = (0.2, 1.2),
        local_blur_prob: float = 0.2,
        local_blur_ratio: tuple[float, float] | list[float] = (0.1, 0.35),
        noise_prob: float = 0.5,
        poisson_fraction: float = 0.3,
        noise_std: tuple[float, float] | list[float] = (0.01, 0.05),
        poisson_peak: tuple[float, float] | list[float] = (30.0, 100.0),
        jitter_prob: float = 0.3,
        brightness: tuple[float, float] | list[float] = (0.8, 1.2),
        contrast: tuple[float, float] | list[float] = (0.8, 1.2),
        mask_prob: float = 0.5,
        mask_ratio: tuple[float, float] | list[float] = (0.05, 0.25),
        mask_count: int = 2,
        stripe_prob: float = 0.2,
        stripe_width_ratio: tuple[float, float] | list[float] = (0.01, 0.05),
        stripe_count: int = 2,
    ) -> None:
        self.image_dir = Path(image_dir)
        self.images = _list_image_files(self.image_dir)
        self.image_size = int(image_size)
        self.crop_size = int(crop_size) if crop_size is not None else None
        self.split = split
        self.normalize = normalize
        self.mean = mean
        self.std = std
        self.seed = int(seed)

        self.blur_prob = float(blur_prob)
        self.blur_sigma = blur_sigma
        self.local_blur_prob = float(local_blur_prob)
        self.local_blur_ratio = local_blur_ratio
        self.noise_prob = float(noise_prob)
        self.poisson_fraction = float(poisson_fraction)
        self.noise_std = noise_std
        self.poisson_peak = poisson_peak
        self.jitter_prob = float(jitter_prob)
        self.brightness = brightness
        self.contrast = contrast
        self.mask_prob = float(mask_prob)
        self.mask_ratio = mask_ratio
        self.mask_count = int(mask_count)
        self.stripe_prob = float(stripe_prob)
        self.stripe_width_ratio = stripe_width_ratio
        self.stripe_count = int(stripe_count)
        self.to_tensor = transforms.ToTensor()

        self._validate_settings()

    def _validate_settings(self) -> None:
        if self.image_size <= 0:
            raise ValueError("image_size must be positive")
        if self.crop_size is not None and not 0 < self.crop_size <= self.image_size:
            raise ValueError("crop_size must be positive and no larger than image_size")
        if self.normalize not in {"none", "per_image", "fixed"}:
            raise ValueError(f"Unknown normalization mode: {self.normalize}")
        if self.normalize == "fixed" and (self.mean is None or self.std is None):
            raise ValueError("fixed normalization requires both mean and std")
        probabilities = {
            "blur_prob": self.blur_prob,
            "local_blur_prob": self.local_blur_prob,
            "noise_prob": self.noise_prob,
            "poisson_fraction": self.poisson_fraction,
            "jitter_prob": self.jitter_prob,
            "mask_prob": self.mask_prob,
            "stripe_prob": self.stripe_prob,
        }
        for name, value in probabilities.items():
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1, got {value}")

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        # Training samples change from epoch to epoch.  Validation uses a local
        # generator so the exact corruption for image ``idx`` never changes.
        generator = None
        if self.split != "train":
            generator = torch.Generator().manual_seed(self.seed + int(idx))

        image = Image.open(self.images[idx]).convert("L")
        image = image.resize((self.image_size, self.image_size), Image.BILINEAR)
        clean = self.to_tensor(image).to(torch.float32)
        # clean = self._crop(clean, generator) # 暂时先不裁剪，避免裁剪后模型变成局部太阳识别器
        corrupted = self._corrupt(clean.clone(), generator)
        corrupted, clean = self._normalize_pair(corrupted, clean)
        return corrupted, clean

    def _crop(self, image: torch.Tensor, generator: torch.Generator | None) -> torch.Tensor:
        if self.crop_size is None or self.crop_size == self.image_size:
            return image

        limit = self.image_size - self.crop_size
        top = _sample_int(0, limit, generator)
        left = _sample_int(0, limit, generator)
        return image[:, top : top + self.crop_size, left : left + self.crop_size]

    def _corrupt(self, image: torch.Tensor, generator: torch.Generator | None) -> torch.Tensor:
        """按固定顺序叠加彼此独立采样的退化。

        当前顺序是全局模糊 -> 局部模糊 -> 噪声 -> 光度扰动 -> 矩形遮挡
        -> 条带遮挡。这里的 ``corruption`` 是所有人为退化的总称，blur 只是
        其中模拟失焦或分辨率下降的一类。
        """

        result = image

        # 全图高斯模糊：模拟整幅观测轻微失焦或分辨率下降。
        if _event(self.blur_prob, generator):
            sigma = _sample_uniform(self.blur_sigma, generator)
            result = TF.gaussian_blur(result, self._blur_kernel_size(sigma, result.shape[-2:]), [sigma, sigma])

        # 局部高斯模糊：模拟局部成像质量下降，可能和全图模糊同时出现。
        if _event(self.local_blur_prob, generator):
            result = self._apply_local_blur(result, generator)

        # 传感器噪声：触发后再按 poisson_fraction 选择 Poisson/Gaussian。
        if _event(self.noise_prob, generator):
            result = self._apply_noise(result, generator)

        # 曝光与归一化波动：对比度围绕当前均值变化，亮度做整体乘法。
        if _event(self.jitter_prob, generator):
            contrast = _sample_uniform(self.contrast, generator)
            brightness = _sample_uniform(self.brightness, generator)
            channel_mean = result.mean(dim=(-2, -1), keepdim=True)
            result = (result - channel_mean) * contrast + channel_mean
            result = result * brightness

        # 两种遮挡均使用原 clean 图像均值填充，避免纯黑块成为过强捷径。
        fill_value = float(image.mean().item())
        # 矩形遮挡：让网络利用邻域与长程结构补全缺失区域。
        if _event(self.mask_prob, generator):
            result = self._apply_rectangle_masks(result, fill_value, generator)

        # 条带遮挡：模拟横向或纵向的局部观测缺失/读出异常。
        if _event(self.stripe_prob, generator):
            result = self._apply_stripe_masks(result, fill_value, generator)

        return result.clamp(0.0, 1.0)

    @staticmethod
    def _blur_kernel_size(sigma: float, shape: tuple[int, int]) -> list[int]:
        size = max(3, int(math.ceil(sigma * 6.0)))
        if size % 2 == 0:
            size += 1
        max_size = min(shape)
        if max_size % 2 == 0:
            max_size -= 1
        size = min(size, max(max_size, 3))
        return [size, size]

    def _apply_local_blur(
        self, image: torch.Tensor, generator: torch.Generator | None
    ) -> torch.Tensor:
        height, width = image.shape[-2:]
        ratio = _sample_uniform(self.local_blur_ratio, generator)
        patch_h = max(2, int(height * math.sqrt(ratio)))
        patch_w = max(2, int(width * math.sqrt(ratio)))
        top = _sample_int(0, height - patch_h, generator)
        left = _sample_int(0, width - patch_w, generator)
        sigma = _sample_uniform(self.blur_sigma, generator)
        blurred = TF.gaussian_blur(image, self._blur_kernel_size(sigma, image.shape[-2:]), [sigma, sigma])
        result = image.clone()
        result[:, top : top + patch_h, left : left + patch_w] = blurred[
            :, top : top + patch_h, left : left + patch_w
        ]
        return result

    def _apply_noise(self, image: torch.Tensor, generator: torch.Generator | None) -> torch.Tensor:
        if _event(self.poisson_fraction, generator):
            peak = _sample_uniform(self.poisson_peak, generator)
            return torch.poisson(image.clamp(0.0, 1.0) * peak, generator=generator) / peak
        std = _sample_uniform(self.noise_std, generator)
        noise = torch.randn(image.shape, generator=generator, dtype=image.dtype) * std
        return image + noise

    def _apply_rectangle_masks(
        self, image: torch.Tensor, fill_value: float, generator: torch.Generator | None
    ) -> torch.Tensor:
        result = image.clone()
        height, width = image.shape[-2:]
        total_ratio = _sample_uniform(self.mask_ratio, generator)
        count = max(self.mask_count, 1)
        area_per_mask = height * width * total_ratio / count

        for _ in range(count):
            aspect = _sample_uniform((0.5, 2.0), generator)
            mask_h = min(height, max(1, int(math.sqrt(area_per_mask / aspect))))
            mask_w = min(width, max(1, int(math.sqrt(area_per_mask * aspect))))
            top = _sample_int(0, height - mask_h, generator)
            left = _sample_int(0, width - mask_w, generator)
            result[:, top : top + mask_h, left : left + mask_w] = fill_value
        return result

    def _apply_stripe_masks(
        self, image: torch.Tensor, fill_value: float, generator: torch.Generator | None
    ) -> torch.Tensor:
        result = image.clone()
        height, width = image.shape[-2:]
        for _ in range(max(self.stripe_count, 1)):
            vertical = _event(0.5, generator)
            if vertical:
                stripe_w = max(1, int(width * _sample_uniform(self.stripe_width_ratio, generator)))
                left = _sample_int(0, width - stripe_w, generator)
                result[:, :, left : left + stripe_w] = fill_value
            else:
                stripe_h = max(1, int(height * _sample_uniform(self.stripe_width_ratio, generator)))
                top = _sample_int(0, height - stripe_h, generator)
                result[:, top : top + stripe_h, :] = fill_value
        return result

    def _normalize_pair(
        self, corrupted: torch.Tensor, clean: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # 归一化统计量只从 clean target 计算，再用于输入和目标两者。
        if self.normalize == "none":
            return corrupted, clean
        if self.normalize == "fixed":
            assert self.mean is not None and self.std is not None
            mean = clean.new_tensor(self.mean)
            std = clean.new_tensor(self.std)
        else:
            mean = clean.mean()
            std = clean.std()
        return (corrupted - mean) / (std + 1e-8), (clean - mean) / (std + 1e-8)


def build_pretrain_dataloaders(cfg) -> tuple[DataLoader, DataLoader]:
    """Create restoration pretraining loaders from ``PretrainConfig``."""

    common = {
        "image_size": cfg.image_size,
        "crop_size": cfg.crop_size,
        "normalize": cfg.normalize,
        "mean": cfg.norm_mean,
        "std": cfg.norm_std,
        "seed": cfg.seed,
        "blur_prob": cfg.blur_prob,
        "blur_sigma": cfg.blur_sigma,
        "local_blur_prob": cfg.local_blur_prob,
        "local_blur_ratio": cfg.local_blur_ratio,
        "noise_prob": cfg.noise_prob,
        "poisson_fraction": cfg.poisson_fraction,
        "noise_std": cfg.noise_std,
        "poisson_peak": cfg.poisson_peak,
        "jitter_prob": cfg.jitter_prob,
        "brightness": cfg.brightness,
        "contrast": cfg.contrast,
        "mask_prob": cfg.mask_prob,
        "mask_ratio": cfg.mask_ratio,
        "mask_count": cfg.mask_count,
        "stripe_prob": cfg.stripe_prob,
        "stripe_width_ratio": cfg.stripe_width_ratio,
        "stripe_count": cfg.stripe_count,
    }
    train_set = MambaRestorationDataset(cfg.train_images, split="train", **common)
    val_set = MambaRestorationDataset(cfg.val_images, split="val", **common)

    shuffle_generator = torch.Generator().manual_seed(cfg.seed)
    loader_common = {
        "batch_size": cfg.batch_size,
        "num_workers": cfg.num_workers,
        "pin_memory": cfg.pin_memory,
        "persistent_workers": cfg.num_workers > 0,
    }
    train_loader = DataLoader(
        train_set, shuffle=True, generator=shuffle_generator, **loader_common
    )
    val_loader = DataLoader(val_set, shuffle=False, **loader_common)
    return train_loader, val_loader
