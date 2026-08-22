"""Configuration for Mamba solar-image restoration pretraining."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import json
from pathlib import Path
from typing import Any


@dataclass
class PretrainConfig:
    # 实验标识：决定输出目录为 output_root/experiment_name。
    experiment_name: str = "mamba_restoration"
    model_name: str = "mamba_unet"
    notes: str = ""

    # 无标注图像目录。预训练 dataset 只读图像，不需要分割 mask。
    train_images: str = "../unlabeled/train/imgs"
    val_images: str = "../unlabeled/valid/imgs"
    output_root: str = "pretrain_runs"

    # image_size 是统一 resize 后的边长。crop_size 当前是保留字段；dataset 中
    # 为保留完整日面结构暂未执行 crop，因此它目前不会改变实际输入尺寸。
    image_size: int = 1024
    crop_size: int | None = 512
    in_channels: int = 1
    num_classes: int = 1
    base_channels: int = 32

    # 优化器与运行设置。resume_from 保存的是目标 run 下的 latest.pth。
    epochs: int = 200
    batch_size: int = 4
    num_workers: int = 2
    learning_rate: float = 5e-4
    weight_decay: float = 0.05
    seed: int = 42
    device: str = "auto"
    pin_memory: bool = True
    grad_clip_norm: float | None = 1.0
    resume_from: str | None = None

    # 归一化。per_image 使用 clean 图像的均值/标准差，同时处理 corrupted
    # 与 clean；不能分别归一化，否则亮度/对比度扰动会被抵消。
    normalize: str = "per_image"
    norm_mean: float | None = None
    norm_std: float | None = None

    # 全图高斯模糊：blur_prob 是每张图触发概率；blur_sigma 的单位是 resize
    # 后图像的像素，实际 sigma 在区间内均匀采样。
    blur_prob: float = 0.5
    blur_sigma: tuple[float, float] = (0.2, 1.2)

    # 局部高斯模糊：独立于全图模糊触发。local_blur_ratio 表示被选中矩形
    # 区域占整张图的面积比例，模糊强度仍复用 blur_sigma。
    local_blur_prob: float = 0.2
    local_blur_ratio: tuple[float, float] = (0.1, 0.35)

    # 传感器噪声：noise_prob 先决定是否加噪；触发后，poisson_fraction 再
    # 决定使用 Poisson 噪声，其余情况使用 Gaussian 噪声。
    noise_prob: float = 0.5
    poisson_fraction: float = 0.3
    # Gaussian 标准差基于加噪前 [0, 1] 灰度；例如 0.05 约等于 12.75/255。
    noise_std: tuple[float, float] = (0.01, 0.05)
    # Poisson peak 可理解为有效光子计数尺度；值越小噪声越强，越大越弱。
    poisson_peak: tuple[float, float] = (30.0, 100.0)

    # 光度扰动：触发后分别采样亮度乘数和围绕图像均值的对比度乘数。
    jitter_prob: float = 0.3
    brightness: tuple[float, float] = (0.8, 1.2)
    contrast: tuple[float, float] = (0.8, 1.2)

    # 随机矩形遮挡：mask_ratio 是所有矩形期望覆盖的总面积比例，mask_count
    # 是矩形数量。重叠时实际覆盖面积可能略小；填充值为 clean 图像均值。
    mask_prob: float = 0.5
    mask_ratio: tuple[float, float] = (0.05, 0.25)
    mask_count: int = 2

    # 条带遮挡：每条以 50% 概率选择横向或纵向；width_ratio 是条带宽度
    # 相对对应图像边长的比例，stripe_count 是触发后生成的条带数量。
    stripe_prob: float = 0.2
    stripe_width_ratio: tuple[float, float] = (0.01, 0.05)
    stripe_count: int = 2

    # 恢复损失：total = l1 + edge + laplacian，以下字段是各分量乘数。
    l1_weight: float = 1.0
    edge_weight: float = 0.5
    laplacian_weight: float = 0.2

    # 每隔多少 epoch 保存一次验证集三联图，以及每次保存几组。
    sample_interval: int = 10
    sample_count: int = 3

    def run_dir(self) -> Path:
        return Path(self.output_root) / self.experiment_name


def load_pretrain_config(
    path: str | Path, overrides: dict[str, Any] | None = None
) -> PretrainConfig:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as file:
        raw = json.load(file)

    allowed = {field.name for field in fields(PretrainConfig)}
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(f"Unknown pretraining config fields in {config_path}: {unknown}")

    if overrides:
        unknown_overrides = sorted(set(overrides) - allowed)
        if unknown_overrides:
            raise ValueError(f"Unknown pretraining overrides: {unknown_overrides}")
        raw.update({key: value for key, value in overrides.items() if value is not None})

    for field_name in (
        "blur_sigma",
        "local_blur_ratio",
        "noise_std",
        "poisson_peak",
        "brightness",
        "contrast",
        "mask_ratio",
        "stripe_width_ratio",
    ):
        if field_name in raw:
            raw[field_name] = tuple(raw[field_name])

    cfg = PretrainConfig(**raw)
    if cfg.model_name != "mamba_unet":
        raise ValueError("The restoration pretraining entry currently supports only model_name='mamba_unet'")
    if cfg.in_channels != 1 or cfg.num_classes != 1:
        raise ValueError("Solar restoration pretraining currently requires one input and one output channel")
    if cfg.epochs <= 0 or cfg.batch_size <= 0:
        raise ValueError("epochs and batch_size must be positive")
    if cfg.num_workers < 0:
        raise ValueError("num_workers cannot be negative")
    if cfg.sample_interval <= 0 or cfg.sample_count <= 0:
        raise ValueError("sample_interval and sample_count must be positive")
    if cfg.mask_count <= 0 or cfg.stripe_count <= 0:
        raise ValueError("mask_count and stripe_count must be positive")

    bounded_ranges = {
        "local_blur_ratio": cfg.local_blur_ratio,
        "mask_ratio": cfg.mask_ratio,
        "stripe_width_ratio": cfg.stripe_width_ratio,
    }
    positive_ranges = {
        "blur_sigma": cfg.blur_sigma,
        "noise_std": cfg.noise_std,
        "poisson_peak": cfg.poisson_peak,
        "brightness": cfg.brightness,
        "contrast": cfg.contrast,
    }
    for name, bounds in {**bounded_ranges, **positive_ranges}.items():
        if len(bounds) != 2 or bounds[0] > bounds[1]:
            raise ValueError(f"{name} must contain an ordered [min, max] pair")
    for name, bounds in bounded_ranges.items():
        if bounds[0] < 0 or bounds[1] > 1:
            raise ValueError(f"{name} values must be between 0 and 1")
    for name, bounds in positive_ranges.items():
        if bounds[0] < 0 or (name != "noise_std" and bounds[0] == 0):
            raise ValueError(f"{name} values must be positive")
    return cfg


def save_pretrain_config_snapshot(cfg: PretrainConfig, out_path: str | Path) -> None:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(cfg), indent=2, ensure_ascii=False), encoding="utf-8")
