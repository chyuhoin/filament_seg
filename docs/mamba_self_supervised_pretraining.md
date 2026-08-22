# Mamba-UNet 自监督预训练设计与实现

这份文档描述端到端自监督预训练任务。目标是先用无标注太阳图像训练一个图像恢复版 Mamba-UNet，再把学到的 encoder 权重迁移到太阳暗条二值分割任务。

当前第一版已经实现。实际模型类是 `LMambaUNet`，即本项目不依赖
`selective_scan` 扩展的 LiteVMamba-UNet。预训练与监督分割仍使用同一套网络结构，
但训练入口、配置、dataset、loss 和运行目录彼此独立。

## 已实现文件

```text
filament_seg/data/pretrain_dataset.py       # 无标注 corrupted/clean dataset
filament_seg/engine/pretrain_config.py      # 独立 PretrainConfig
filament_seg/engine/restoration_losses.py   # L1 + Sobel + Laplacian
filament_seg/engine/pretrainer.py            # 预训练循环与运行产物
scripts/pretrain_mamba_restoration.py        # 命令行入口
configs/pretraining/mamba_restoration.json   # 默认预训练配置
configs/improvements/mamba_unet_restoration_finetune.json
```

## 目标

预训练阶段：

```text
corrupted solar image -> clean solar image
```

微调阶段：

```text
solar image -> filament mask
```

第一阶段得到的是图像恢复模型，也可以理解成去噪/修复 Mamba-UNet。第二阶段得到的才是暗条分割 Mamba-UNet。这样做的理由是：当前暗条 mask 前景非常稀疏，直接使用粗粒度 MAE patch 重建不一定能学到细长边界；而图像恢复任务更容易迫使 encoder 学习太阳图像里的纹理、边缘、连续结构和长程依赖。

## 设计边界

- 复用当前 `filament_seg/models/advanced_unets.py` 里的 `LMambaUNet` 结构。
- 不使用标准的复杂版 Mamba-UNet 的 `SS2D/selective_scan` 实现。
- 自监督预训练单独写训练入口，不混进现有监督分割训练器。
- 现有 `scripts/train_experiment.py` 继续只负责分割实验。
- 预训练 checkpoint 不提交到 git，训练产物默认放在本地 `pretrain_runs/`，需要分享时再单独发布为 release artifact。

## 实现组成

### 1. 预训练 dataset

位置：

```text
filament_seg/data/pretrain_dataset.py
```

类名：

```python
class MambaRestorationDataset(Dataset):
    ...
```

核心职责：

- 读取无标注太阳图像。
- resize 到配置里的 `image_size`（或者无需 resize）。
- 构造 clean target。
- 对 clean image 施加模糊、遮挡、噪声和亮度扰动，得到 corrupted input。
- 返回 `(corrupted_tensor, clean_tensor)`。

因为模型输入应该是被破坏的图像，监督目标才是原始图像。

当前支持的扰动：

- Gaussian blur：模拟低质量观测或局部失焦。
- Gaussian/Poisson noise：模拟传感器噪声。
- brightness/contrast jitter：模拟曝光和归一化波动。
- random rectangular mask：模拟局部遮挡。
- random stripe mask：模拟条带缺失或局部观测异常。
- optional local blur：只模糊局部区域，而不是整张图。

默认不会把扰动做得太重。目标不是训练修图模型，而是让 encoder 学到对暗条分割有用的结构；初始配置采用轻到中等强度：

```text
blur_sigma: 0.2 - 1.2
noise_std: 0.01 - 0.05
mask_ratio: 0.05 - 0.25
brightness: 0.8 - 1.2
contrast: 0.8 - 1.2
```

实现补充了两个可复现性约束：

- 当前保留完整日面、不执行 crop；验证集按 `seed + image_index` 固定扰动，避免每轮
  validation 输入变化。
- `per_image` 模式只从 clean target 计算一次均值和标准差，再同时应用到
  corrupted 与 clean；如果分别归一化，brightness/contrast corruption 会被抵消。

### 2. Restoration loss

位置：

```text
filament_seg/engine/restoration_losses.py
```

类名：

```python
class RestorationLoss(nn.Module):
    ...
```

第一版建议组合：

```text
total = l1_weight * L1(recon, clean)
      + edge_weight * L1(Sobel(recon), Sobel(clean))
      + laplacian_weight * L1(Laplacian(recon), Laplacian(clean))
```

推荐初始权重：

```text
l1_weight = 1.0
edge_weight = 0.5
laplacian_weight = 0.2
```

因为不是分割任务，所以不能用分割损失。

为什么加边缘项：

- 暗条是细长结构，单纯 L1/MSE 容易偏向背景平滑。
- Sobel/Laplacian 能让模型更重视边界、细丝和局部结构变化。
- `history.csv` 同时记录 raw 与乘权后的三个分量，便于检查权重是否只是在做数值缩放。

### 3. 预训练入口

位置：

```text
scripts/pretrain_mamba_restoration.py
```

职责：

- 读取预训练配置。
- 构建 `MambaRestorationDataset`。
- 构建 `LMambaUNet(in_channels=1, num_classes=1)`。
- 使用 restoration loss 训练图像恢复任务。
- 记录 `history.csv`。
- 按 validation restoration loss 保存 `best.pth`。
- 保存少量恢复可视化样例。
- 写出 `summary.json`。

训练脚本不应该调用现有的 `CompositeSegmentationLoss`、`BinarySegmentationStats` 或 `save_predictions()`。这些都是分割语义。

预训练输出建议写到：

```text
pretrain_runs/<experiment_name>/
```

建议输出文件：

```text
resolved_config.json
history.csv
latest.pth
best.pth
samples/
summary.json
```

其中 `samples/` 可以保存：

```text
000_clean.png
000_corrupted.png
000_recon.png
```

这样可以肉眼确认模型不是只学到平滑背景。

脚本额外支持 `--resume <checkpoint>` 断点续训。checkpoint 保存模型、优化器、
当前 epoch、历史最佳 validation loss、最佳 epoch 和完整配置快照。

### 4. 预训练配置文件

位置：

```text
configs/pretraining/mamba_restoration.json
```

建议字段：

```json
{
  "experiment_name": "mamba_restoration",
  "model_name": "mamba_unet",
  "train_images": "../unlabeled/train/imgs",
  "val_images": "../unlabeled/valid/imgs",
  "output_root": "pretrain_runs",
  "image_size": 1024,
  "crop_size": null,
  "in_channels": 1,
  "num_classes": 1,
  "base_channels": 32,
  "epochs": 200,
  "batch_size": 4,
  "num_workers": 2,
  "learning_rate": 0.0005,
  "weight_decay": 0.05,
  "device": "auto",
  "normalize": "per_image",
  "blur_prob": 0.5,
  "noise_prob": 0.5,
  "mask_prob": 0.5,
  "stripe_prob": 0.2,
  "jitter_prob": 0.3,
  "l1_weight": 1.0,
  "edge_weight": 0.5,
  "laplacian_weight": 0.2
}
```

实现没有把预训练配置和分割 `ExperimentConfig` 合并，而是单独定义
`PretrainConfig`，避免把分割字段和恢复字段混在一起。

### 5. 权重迁移逻辑

位置：

```text
filament_seg/models/pretrained.py
```

已实现函数：

```python
def load_mamba_restoration_weights(model, checkpoint_path, scope="encoder"):
    ...
```

第一版优先加载：

```text
enc1
enc2
enc3
enc4
bottleneck
```

默认不加载：

```text
dec4
dec3
dec2
dec1
head
```

原因：

- encoder 和 bottleneck 学到的是太阳图像的底层纹理、边界和长程结构。
- restoration decoder 学的是灰度图恢复。
- segmentation decoder 学的是二值 mask 生成，两者语义不同。

可以做消融，但不要一开始就混在主结果里：

| 方案 | 加载范围 | 目的 |
| --- | --- | --- |
| random | 不加载 | 当前监督 Mamba baseline |
| encoder | `enc* + bottleneck` | 主推荐方案 |
| encoder_decoder | 跳过 `head`，加载其余 shape 匹配权重 | 测试 restoration decoder 是否可迁移 |
| full_non_head_low_lr | 加载非 head 权重，并给预训练部分较小 LR | 更激进的迁移实验 |

`scope="encoder_decoder"` 可用于加载除 `head` 外的所有 shape-compatible
权重，但只作为消融选项。找不到任何兼容权重时会直接报错，避免静默退回随机初始化。

### 6. 分割微调配置

位置：

```text
configs/improvements/mamba_unet_restoration_finetune.json
```

当前配置在监督 baseline 的基础上新增：

```json
{
  "experiment_name": "improvement_6_mamba_unet_restoration_finetune",
  "pretrained_path": "pretrain_runs/mamba_restoration/best.pth",
  "pretrained_scope": "encoder"
}
```

`ExperimentConfig` 已加入 `pretrained_scope`；`factory.py` 会在
`model_name == "mamba_unet"` 且 `pretrained_path` 非空时执行迁移。

## 推荐实验顺序

### Step 1: 复用当前监督 baseline

保留当前随机初始化 Mamba-UNet 结果：

```text
configs/improvements/mamba_unet.json
```

这是后续所有预训练收益的对照组。

### Step 2: 训练 restoration Mamba-UNet

运行：

```bash
python scripts/pretrain_mamba_restoration.py \
  --config configs/pretraining/mamba_restoration.json
```

训练完成后检查：

- `history.csv` 中 validation restoration loss 是否下降。
- `samples/` 中 recon 是否保留暗条边界，而不是变成平滑背景。
- `best.pth` 是否包含模型权重和配置快照。

### Step 3: 分割微调

运行：

```bash
python scripts/train_experiment.py \
  --config configs/improvements/mamba_unet_restoration_finetune.json
```

比较：

- best val IoU。
- prediction/test IoU。
- 收敛速度，例如前 50 epoch 的 val IoU。
- 是否降低全背景塌缩风险。

### Step 4: 整理实验结果

至少保留三组：

| 实验 | 说明 |
| --- | --- |
| `mamba_unet` | 随机初始化监督训练 |
| `mamba_unet_restoration_encoder` | 只加载 restoration encoder |
| `mamba_unet_restoration_non_head` | 加载除 head 外的 shape 匹配权重 |

## 关键风险

### 1. 预训练任务太容易

如果 corrupted image 和 clean image 差别太小，模型可能只是复制输入，encoder 学不到额外结构。

应对：

- 增加轻中等遮挡。
- 使用局部 blur。
- 增加边缘损失。
- 检查 sample 可视化。

### 2. 预训练任务太难

如果遮挡过大或模糊过强，模型可能学到平均太阳背景，反而损伤细长暗条。

应对：

- 降低 mask ratio。
- 降低 blur sigma。
- 保存 recon 样例，确认细节没有被抹掉。

## 验收标准

第一版工程实现应至少满足：

1. `python scripts/pretrain_mamba_restoration.py --config configs/pretraining/mamba_restoration.json --epochs 1` 能跑通。
2. `pretrain_runs/<experiment_name>/history.csv` 正常记录 loss。
3. `best.pth` 能被分割模型加载 encoder 权重。
4. `configs/improvements/mamba_unet_restoration_finetune.json` 能启动监督微调。
5. 同样 split 和同样分割 loss 下，报告随机初始化 Mamba 与 restoration-pretrained Mamba 的 `val_iou` 对比。

前四项已有自动 smoke test 覆盖。第五项属于正式实验验收，需要用真实无标注数据完成
预训练和分割微调后再报告，不能由合成 smoke-test 图像代替。

## 暂不做的事情

- 不在第一版引入复杂版 `SS2D/selective_scan`。
- 不使用 AI 生成太阳图像。
- 不把无标注预训练 checkpoint 提交进 git。
- 不把 ConvNeXt 背景塌缩问题混进这条主线。
- 不修改当前监督分割 metric 口径。
