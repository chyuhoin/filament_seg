# Solar Filament Segmentation

这是一个面向太阳暗条分割的 PyTorch 实验项目。仓库的核心目标是把一组 baseline、Swin-UNet/MAE、Mamba-UNet 等实验放进
统一的配置、训练、评估和结果记录流程里，方便后续继续做自监督预训练和小样本微调比较。

正常训练统一走一个入口：

```bash
python scripts/train_experiment.py --config configs/baselines/unet.json
```

## 当前状态

- `configs/` 保存每个实验的 JSON 配置；训练入口不写模型专属逻辑。
- `filament_seg/` 是运行时包，包含数据集、模型、loss、metric 和训练循环。
- `runs/`、`runs-old/`、checkpoint、预测 mask、数据集和本地预训练权重不会提交到 git。
- ConvNeXt U-Net 当前实验出现了 0 IoU 的背景塌缩现象，原因还没有完全定位，
  因此先作为未完成实验保留，不把它当成有效改进结论。

**重点**：当前 `mamba_unet` 是本地轻量实现：保留 Mamba-UNet 的二维方向扫描思想，但是不依赖 `mamba_ssm` 或 `causal-conv1d` CUDA 扩展。
它的正式名称应该叫 `LiteVMamba-Unet`，不是标准 Mamba-Unet。它的结构是这样的：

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
| Attention U-Net | `configs/improvements/attention_unet.json` | 带 gated skip connection 的 Attention U-Net。 |
| ConvNeXt U-Net | `configs/improvements/convnext_unet.json` | 当前保留为待诊断实验，已有运行出现背景塌缩。 |
| Failed attempts | `configs/failed_attempts/*.json` | 保留 AMAE/NoR-MAE teacher 蒸馏尝试，便于复盘。 |

## 常用命令

单个实验：

```bash
python scripts/train_experiment.py --config configs/improvements/mamba_unet.json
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

## 当前本地结果

下面是当前本地 `runs/` 中已有 `summary.json` 的一轮结果，仓库不会提交这些运行产物。数值用于说明当前实验背景，不代表最终论文表格。

| 实验 | best val IoU | prediction IoU | 备注 |
| --- | ---: | ---: | --- |
| Mamba-UNet | 0.7374 | 0.7253 | 当前最值得继续做预训练的方向。 |
| Attention U-Net | 0.7295 | 0.7155 | 接近 U-Net。 |
| U-Net | 0.7280 | 0.7204 | 强 baseline，后续预训练必须和它公平比较。 |
| Swin-UNet + MAE | 0.6914 | 0.6864 | 预训练收益有限，可能和预训练任务/patch 尺度不匹配有关。 |
| Swin-UNet | 0.6831 | 0.6857 | 低于 U-Net 和 Mamba-UNet。 |
| DeepLabV3 | 0.6061 | 0.5937 | 明显较弱。 |
| ConvNeXt U-Net | 0.0000 | 0.0000 | 未解决的背景塌缩案例。 |

以上所有实验均使用自制数据增强和优化后的 IoU，与数据集论文里的结果不能直接对比。数据集提出者的论文里给到 U-Net 的 IoU 是0.69左右，没有使用数据增强。

## 下一步方向

短期重点是给 `mamba_unet` 做自监督预训练，因为实验已经证明 Swin-MAE 的粗粒度
patch 重建有问题。更合理的路线是让 Mamba encoder 在无标注太阳图像上学习高分辨率
结构、边界和细长纹理，再把 encoder 权重迁移回监督分割。

具体地说，要用泽尼克多项式构造 15000 张以上的 “模糊图像 - 清晰图像” 对。
拿 mamba_unet 训练一个重建图像的 “去噪 unet”，通过 15000 张图像充分训练它的特征提取能力，然后作为预训练模型加载给分割 unet。

