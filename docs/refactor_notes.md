# 重构说明

这份文档记录旧 `distill/` 代码是如何整理到新项目结构里的。

## 旧脚本映射

| 旧文件 | 新位置 | 状态 |
| --- | --- | --- |
| `unet_dataset.py` | `filament_seg/data/filament_dataset.py` | 合并了原来的 train/val 数据集类，统一成一个数据集实现。 |
| `unet_utils.py` | `filament_seg/engine/losses.py`, `filament_seg/models/pretrained.py` | loss 和 checkpoint/预训练加载逻辑拆开管理。 |
| `try_segf.py` | `scripts/train_experiment.py` + 配置文件 | 不再作为直接入口。旧脚本虽然名字含糊，但实际构建的是 `swin_segformer`。 |
| `try_unet_transfer.py` | `configs/improvements/swin_unet_mae_finetune.json` | 替换为共享训练器和 Swin-MAE 权重加载工具。 |
| `try_unet_distill.py` | `configs/failed_attempts/distillation_feature_alignment.json`, `filament_seg/distill/feature_distillation.py` | 作为失败尝试的复现实验路径保留。 |
| `try_unet_distill_v2.py` | `configs/failed_attempts/distillation_attention_alignment.json` | 作为 attention-alignment 蒸馏消融保留。 |
| `diagnose_features.py` | 没有提升为主入口 | 可以作为一次性分析脚本参考，但不属于核心训练流程。 |
| `swin_unet.py` | `filament_seg/models/swin_unet.py` | 复制到模型目录，并通过模型工厂统一调用。 |
| `models_mae.py`, `models_nor_mae.py`, `transformer_utils.py`, `util/pos_embed.py` | `filament_seg/models/` | 为 teacher 和预训练权重兼容性保留。 |

## 主要变化

- 现在所有监督分割实验共用一个训练入口。
- baseline 通过明确的配置文件表达，不再散落在 `try_*.py` 里。
- MAE 微调通过 `pretrained_path` 和 `freeze_encoder_stages` 表达。
- 蒸馏被隔离在 `filament_seg/distill/` 下，并明确标记为失败尝试。整理后的版本把 teacher blocks `[2, 5, 8, 11]` 映射到 Swin-UNet 的四个 encoder stage `[0, 1, 2, 3]`。
- 指标按整个 split 的像素累计，而不是先按 batch 平均再平均。
- checkpoint、history、预测 mask 和配置快照都有统一输出格式。

## 当前实验解释

目前的工作假设是：

- 直接监督训练是 baseline 组。
- 纯 Swin-UNet 是改进 1。
- Swin-UNet 加 MAE 预训练再做分割微调是改进 2。
- 蒸馏不是当前推荐主线，因为 teacher 特征/logits 可能和稀疏暗条边界不对齐。
- 改进 3 应该通过新增模型模块和新增配置来接入，不要再复制一份训练器。

