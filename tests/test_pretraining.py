from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from filament_seg.data.pretrain_dataset import MambaRestorationDataset
from filament_seg.engine.pretrain_config import PretrainConfig
from filament_seg.engine.pretrainer import run_pretraining
from filament_seg.engine.restoration_losses import RestorationLoss
from filament_seg.models.advanced_unets import LMambaUNet
from filament_seg.models.factory import build_model
from filament_seg.models.pretrained import load_mamba_restoration_weights
from filament_seg.engine.config import ExperimentConfig


def _write_test_images(folder: Path, count: int) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    y, x = np.mgrid[:40, :40]
    for index in range(count):
        solar_disk = np.clip(220 - ((x - 20) ** 2 + (y - 20) ** 2) * 0.35, 10, 240)
        filament = np.where(abs(y - (x // 2 + 8 + index)) < 2, 35, solar_disk)
        Image.fromarray(filament.astype(np.uint8), mode="L").save(folder / f"{index:03d}.png")


class RestorationDatasetTest(unittest.TestCase):
    def test_validation_pair_is_deterministic_and_corrupted(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            image_dir = Path(temp_dir) / "images"
            _write_test_images(image_dir, 1)
            dataset = MambaRestorationDataset(
                image_dir,
                image_size=32,
                crop_size=24,
                split="val",
                seed=7,
                blur_prob=1.0,
                local_blur_prob=1.0,
                noise_prob=1.0,
                poisson_fraction=1.0,
                jitter_prob=1.0,
                mask_prob=1.0,
                stripe_prob=1.0,
            )

            corrupted_a, clean_a = dataset[0]
            corrupted_b, clean_b = dataset[0]
            # 当前预训练保留完整日面，crop_size 是保留字段且不执行裁剪。
            self.assertEqual(tuple(clean_a.shape), (1, 32, 32))
            self.assertTrue(torch.equal(clean_a, clean_b))
            self.assertTrue(torch.equal(corrupted_a, corrupted_b))
            self.assertFalse(torch.equal(corrupted_a, clean_a))
            self.assertAlmostEqual(float(clean_a.mean()), 0.0, places=5)


class RestorationLossTest(unittest.TestCase):
    def test_identical_images_have_zero_component_losses(self) -> None:
        image = torch.rand(2, 1, 16, 16)
        components = RestorationLoss().component_losses(image, image)
        for value in components.values():
            self.assertEqual(float(value), 0.0)


class PretrainingSmokeTest(unittest.TestCase):
    def test_one_epoch_outputs_and_encoder_transfer(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            train_dir = root / "train"
            val_dir = root / "val"
            _write_test_images(train_dir, 2)
            _write_test_images(val_dir, 1)
            cfg = PretrainConfig(
                experiment_name="smoke",
                train_images=str(train_dir),
                val_images=str(val_dir),
                output_root=str(root / "outputs"),
                image_size=32,
                crop_size=32,
                base_channels=2,
                epochs=1,
                batch_size=1,
                num_workers=0,
                device="cpu",
                pin_memory=False,
                sample_count=1,
            )
            summary = run_pretraining(cfg)
            run_dir = cfg.run_dir()

            for relative_path in (
                "resolved_config.json",
                "history.csv",
                "latest.pth",
                "best.pth",
                "summary.json",
                "samples/epoch_0001_000_clean.png",
                "samples/epoch_0001_000_corrupted.png",
                "samples/epoch_0001_000_recon.png",
            ):
                self.assertTrue((run_dir / relative_path).exists(), relative_path)
            saved_summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_summary["best_epoch"], 1)
            self.assertEqual(summary["train_samples"], 2)

            cfg.epochs = 2
            cfg.resume_from = str(run_dir / "latest.pth")
            resumed_summary = run_pretraining(cfg)
            resumed_checkpoint = torch.load(
                run_dir / "latest.pth", map_location="cpu", weights_only=False
            )
            self.assertEqual(resumed_checkpoint["epoch"], 2)
            self.assertIn(resumed_summary["best_epoch"], (1, 2))
            self.assertEqual(len((run_dir / "history.csv").read_text().splitlines()), 3)

            target = LMambaUNet(base_channels=2)
            original_head = target.head.weight.detach().clone()
            loaded = load_mamba_restoration_weights(target, run_dir / "best.pth", scope="encoder")
            self.assertGreater(loaded, 0)
            self.assertTrue(torch.equal(target.head.weight, original_head))

            fine_tune_cfg = ExperimentConfig(
                model_name="mamba_unet",
                base_channels=2,
                pretrained_path=str(run_dir / "best.pth"),
                pretrained_scope="encoder",
            )
            fine_tune_model = build_model(fine_tune_cfg)
            self.assertEqual(tuple(fine_tune_model(torch.rand(1, 1, 32, 32)).shape), (1, 1, 32, 32))


if __name__ == "__main__":
    unittest.main()
