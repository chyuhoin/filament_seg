# Solar Filament Segmentation

这是一个面向太阳暗条分割的 PyTorch 实验项目。仓库的核心目标是把一组 baseline、Swin-UNet/MAE、Mamba-UNet 等实验放进
统一的配置、训练、评估和结果记录流程里，方便后续继续做自监督预训练和小样本微调比较。

正常训练统一走一个入口：

```bash
python scripts/train_experiment.py --config configs/baselines/unet.json
```

## 当前状态

- `configs/` 保存分割与预训练实验的 JSON 配置；训练入口不写模型专属逻辑。
- `filament_seg/` 是运行时包，包含数据集、模型、loss、metric 和训练循环。
- `runs/`、`pretrain_runs/`、`runs-old/`、checkpoint、预测 mask、数据集和本地预训练权重不会提交到 git。
- ConvNeXt U-Net 当前实验出现了 0 IoU 的背景塌缩现象，原因还没有完全定位，
  因此先作为未完成实验保留，不把它当成有效改进结论。

**重点**：当前 `mamba_unet` 是本地轻量实现：保留 Mamba-UNet 的二维方向扫描思想，但是不依赖 `mamba_ssm` 或 `causal-conv1d` CUDA 扩展。
它的正式名称应该叫 `LiteVMamba-Unet`，不是标准 Mamba-Unet。自监督预训练 + 监督微调（restoration pretrain → 分割微调）路线
目前已跑通，并把分割 val IoU 从纯监督的 0.737 提升到 **0.745**（见下“当前本地结果”）。它的结构是这样的：

```
enc1: DoubleConv
enc2: DoubleConv
enc3: DoubleConv + MambaBlock2D
enc4: DoubleConv + MambaBlock2D
bottleneck: DoubleConv + MambaBlock2D + MambaBlock2D

dec4/dec3/dec2/dec1: 上采样 + skip concat + DoubleConv
head: 1x1 conv 输出 mask logits
```

## 环境安装

推荐在项目根目录创建虚拟环境：

```bash
uv venv
uv pip install -r requirements.txt
```

不用 `uv` 时也可以使用普通 `venv` 和 `pip`：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 数据目录

默认配置沿用当前实验目录约定，注意 dataset 要在本项目目录外边：

```text
../dataset/
  train/
    imgs/
    masks/
  valid/
    imgs/
    masks/
  test/
    imgs/
    masks/
```

图像和 mask 按文件名配对。输入图像会转成单通道灰度图，resize 到配置中的
`image_size`；mask 会转成二值前景/背景。若数据不在默认位置，修改对应配置里的
`train_images`、`train_masks`、`val_images`、`val_masks`、`test_images`、
`test_masks` 字段即可。

自监督预训练只需要无标注图像，不读取 mask。默认目录是：

```text
../unlabeled/
  train/
    imgs/
  valid/
    imgs/
```

`MambaRestorationDataset` 在线生成轻到中等强度的模糊、Gaussian/Poisson
噪声、亮度/对比度扰动、矩形遮挡和条带遮挡，返回
`(corrupted_image, clean_image)`。当前保留完整日面、不执行裁剪；验证集的随机扰动
按图片固定，保证每轮 `val_loss` 可比较。该流程不使用 AI 生成图像。

## 实验配置

| 目标 | 配置文件 | 说明 |
| --- | --- | --- |
| U-Net baseline | `configs/baselines/unet.json` | 纯监督 U-Net。 |
| SegFormer baseline | `configs/baselines/segformer.json` | 本地轻量 SegFormer 风格模型，不加载外部预训练权重。 |
| DeepLab baseline | `configs/baselines/deeplab.json` | 轻量 DeepLabV3/ASPP 风格模型。 |
| SegNet baseline | `configs/baselines/segnet.json` | 使用 max-unpool 的编码器-解码器模型。 |
| Swin-UNet | `configs/improvements/swin_unet.json` | 纯监督 Swin-UNet 分割。 |
| Swin-UNet + MAE | `configs/improvements/swin_unet_mae_finetune.json` | 加载兼容的 Swin-MAE 编码器权重再微调。 |
| Mamba-UNet | `configs/improvements/mamba_unet.json` | 轻量方向扫描 Mamba-UNet，当前为纯监督版本。 |
| Mamba restoration 预训练 | `configs/pretraining/mamba_restoration.json` | 无标注太阳图像的 corrupted-to-clean 自监督预训练。 |
| Mamba restoration 微调 | `configs/improvements/mamba_unet_restoration_finetune.json` | 加载 restoration encoder 与 bottleneck 后做监督分割。 |
| Attention U-Net | `configs/improvements/attention_unet.json` | 带 gated skip connection 的 Attention U-Net。 |
| ConvNeXt U-Net | `configs/improvements/convnext_unet.json` | 当前保留为待诊断实验，已有运行出现背景塌缩。 |
| Failed attempts | `configs/failed_attempts/*.json` | 保留 AMAE/NoR-MAE teacher 蒸馏尝试，便于复盘。 |

预训练 corruption 的逐字段中文解释见
`configs/pretraining/README.zh-CN.md`；紧贴配置结构的注释版见
`configs/pretraining/mamba_restoration.annotated.jsonc`，该 `.jsonc` 只供阅读，
不能作为训练输入。泽尼克光学像差方案见
`docs/zernike_aberration_pretraining.md`，目前只有设计文档，尚未接入代码。

## 常用命令

单个实验：

```bash
python scripts/train_experiment.py --config configs/improvements/mamba_unet.json
```

Mamba 图像恢复预训练：

```bash
python scripts/pretrain_mamba_restoration.py \
  --config configs/pretraining/mamba_restoration.json
```

从 `latest.pth` 断点续训时，`--epochs` 表示目标总 epoch 数：

```bash
python scripts/pretrain_mamba_restoration.py \
  --config configs/pretraining/mamba_restoration.json \
  --resume pretrain_runs/mamba_restoration/latest.pth \
  --epochs 200
```

预训练完成后，用同一个分割入口加载 encoder 与 bottleneck：

```bash
python scripts/train_experiment.py \
  --config configs/improvements/mamba_unet_restoration_finetune.json
```

CPU smoke test。需要有可访问的数据目录，主要用于确认配置、导入和训练循环能跑通：

```bash
python scripts/train_experiment.py \
  --config configs/baselines/unet.json \
  --epochs 1 \
  --batch-size 1 \
  --device cpu \
  --no-predictions
```

批量跑 baseline：

```bash
bash scripts/run_all_baselines.sh
```

断点式排队训练。脚本会跳过已经生成 `summary.json` 的 run：

```bash
caffeinate -dimsu ./scripts/run_remaining_unet_and_improvements.sh
```

单独评估已有 checkpoint：

```bash
python scripts/evaluate_checkpoint.py \
  --config configs/improvements/mamba_unet.json \
  --checkpoint runs/improvement_3_mamba_unet/best.pth \
  --split test
```

## 输出内容

每次运行默认写到 `runs/<experiment_name>/`：

- `resolved_config.json`: 本次实际使用的完整配置。
- `history.csv`: 每个 epoch 的训练和验证指标。
- `latest.pth`: 最后一个 checkpoint。
- `best.pth`: 按最高验证 IoU 保存的 checkpoint。
- `predictions/`: 使用 `best.pth` 导出的阈值化预测 mask。
- `summary.json`: 最佳验证指标和 checkpoint 评估指标。

IoU 口径是按图像计算 IoU 后取平均，更适合当前这类前景极稀疏的暗条 mask。
loss 由 BCE、Dice 和 Focal 组合而成；权重主要用于尺度校准，调整前建议先看
`docs/loss_balance.md`。

预训练输出写到 `pretrain_runs/<experiment_name>/`，同样包含
`resolved_config.json`、`history.csv`、`latest.pth`、`best.pth` 和
`summary.json`。其中 `best.pth` 按最低 validation restoration loss 保存，
`samples/` 定期保存 clean/corrupted/reconstruction 三联样例。恢复 loss 会在
`history.csv` 中同时记录 L1、Sobel、Laplacian 的 raw 与 weighted 分量。

## 当前本地结果

下面是当前本地 `runs/` 中已有 `summary.json` 的一轮结果，仓库不会提交这些运行产物。数值用于说明当前实验背景，不代表最终论文表格。

| 实验 | best val IoU | prediction IoU | 备注 |
| --- | ---: | ---: | --- |
| Mamba-UNet + restoration 预训练 | **0.7446** | 0.7361 | 训练 120 轮、10 块小掩蔽的预训练模型（`mamba_restoration`）+ 监督微调，当前最佳。 |
| Mamba-UNet + restoration 预训练 | 0.7424 | 0.7262 | 训练 50 轮、2 块小掩蔽的预训练模型（`mamba_restoration-1`）+ 监督微调，是前者的早期对比版本。 |
| Mamba-UNet | 0.7374 | 0.7253 | 纯监督，不加预训练。 |
| Attention U-Net | 0.7295 | 0.7155 | 接近 U-Net。 |
| U-Net | 0.7280 | 0.7204 | 强 baseline，后续预训练必须和它公平比较。 |
| Swin-UNet + MAE | 0.6914 | 0.6864 | 预训练收益有限，可能和预训练任务/patch 尺度不匹配有关。 |
| Swin-UNet | 0.6831 | 0.6857 | 低于 U-Net 和 Mamba-UNet。 |
| DeepLabV3 | 0.6061 | 0.5937 | 明显较弱。 |
| ConvNeXt U-Net | 0.0000 | 0.0000 | 未解决的背景塌缩案例。 |

以上所有实验均使用自制数据增强和优化后的 IoU，与数据集论文里的结果不能直接对比。数据集提出者的论文里给到 U-Net 的 IoU 是0.67左右，没有使用数据增强。

对比说明：三个 Mamba-UNet 入口使用同一个训练流程，纯监督 baseline 的 best val IoU 为 0.7374。接入 restoration 自监督预训练后再微调，两个版本都稳定超过纯监督：
微调阶段配置均加载 `pretrained_scope=encoder`、`freeze_encoder_stages=0`，其他超参数与纯监督实验一致（`image_size=1024`、`base_channels=32`、`learning_rate=0.001`、350 epochs）。

自监督预训练进度：第一版（`mamba_restoration-1`，2 块小掩蔽）只训到 50 轮就停，best val restoration loss 0.0191；最终版（`mamba_restoration`，10 块小掩蔽）训练满 120 轮，best val restoration loss 0.0162，明显更低。
微调结论与预训练掩蔽配置对应：最终版（10 块小掩蔽）微调后的 best val IoU 0.7446 高于第一版（2 块小掩蔽）的 0.7424，掩蔽数量更多、预训练更充分的版本微调效果更好。

消融结果：
| 实验 | best val IoU | prediction IoU | 备注 |
| --- | ---: | ---: | --- |
| 原始 U-Net | 0.67 | 0.67 | 来自提出该数据集的原始论文 |
| + 优化 IoU | 0.702 | 0.694 | 组合 iou，bce + dice + focal |
| + 数据增强 | 0.728 | 0.720 | 上下左右翻转、高斯模糊、旋转、对比度 |
| + 类 Mamba 模块 | 0.737 | 0.725 | 不是真的 mamba-unet |
| + d大规模预训练 | 0.7446 | 0.7361 | 25000 张图片，设置掩蔽+模糊+噪声+扰动等自监督任务，训练 120 轮的预训练模型 + 监督微调，当前最佳。 |

## 自监督预训练方向

Swin-MAE 的粗粒度 patch 重建收益有限，已经证明不是 Mamba 路线的最优预训练。更合理的路线是让 Mamba encoder 在无标注太阳图像上学习高分辨率
结构、边界和细长纹理，再把 encoder 权重迁移回监督分割——这条路线已跑通，见上“当前本地结果”中 Mamba-UNet + restoration 预训练两行。

当前已实现 corrupted-to-clean 的在线自监督数据管线和训练入口，无需把破坏后的
图像预先落盘。第一版用可配置的 Gaussian/Poisson 噪声、全局/局部模糊、
光度扰动和遮挡训练图像恢复，再默认把 `enc1` 到 `enc4` 及 `bottleneck`
迁移给分割模型。

实验中发现预训练 corruption 强度需要与细长暗条结构匹配：训练 120 轮的最终版
（`mamba_restoration`，`mask_count=10`、`mask_ratio=[0.01,0.025]`、噪声强度
`noise_std=[0.002,0.01]`）比只训 50 轮的早期版本（`mamba_restoration-1`，
`mask_count=2`、`mask_ratio=[0.0025,0.005]`）得到更低的 restoration loss，
且微调后的分割 val IoU 更高。更符合真实光学退化的泽尼克模糊可以后续作为新的
corruption 算子接入，但不改变 dataset、模型和训练接口。

