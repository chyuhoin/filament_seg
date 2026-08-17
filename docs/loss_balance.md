# Loss 平衡与公平比较

当前监督分割 loss 是：

```text
total = 2 * BCEWithLogits + 1 * Dice + 10 * Focal
```

这些乘数应该理解成尺度校准常数。它们不是在说 BCE 重要性是 2 倍，也不是在说 Focal 重要性是 10 倍。在暗条 mask 很稀疏的情况下，某一项 loss 的标量数值和它实际传给模型的梯度大小可能差很多。

## 为什么同一组 loss 会让某个模型崩掉

几个因素会叠在一起：

- 前景像素很稀疏，所以模型即使全预测背景，也可能得到很高的背景 accuracy。
- BCE 的 `pos_weight`、Focal 的 `alpha` 和 Focal 的 `gamma` 都会改变前景/背景梯度比例。
- Dice loss 是按图像或全局 mask 做归一化的，所以它的梯度强烈依赖当前 batch 里正样本像素有多少。
- 不同结构的初始 logits 分布不一样。Swin 模型、U-Net、SegFormer 即使用同一个 batch，也可能看到非常不同的初始梯度尺度。
- 有些模型输出低分辨率 logits，训练器会先上采样再算 loss；这也会改变梯度的平滑程度。

所以关键诊断不只是看：

```text
raw_bce, raw_dice, raw_focal
```

还要看：

```text
weighted_bce / weighted_dice / weighted_focal 产生的梯度范数
```

## 推荐实验原则

为了公平比较：

1. 主比较中，所有模型使用同一套 loss 配方。
2. 每次运行都记录 raw 和 weighted 的 BCE/Dice/Focal 分量。
3. 对每个模型，在同一个 batch 上运行 `scripts/diagnose_loss_balance.py`。
4. 如果当前 loss 配方不稳定，定义一套新的共享配方，然后让所有受影响模型都在新配方下重跑。
5. 不要给每个模型单独调 loss 权重；除非这个结果明确报告为“模型专属救援消融”，而不是公平的结构比较。

## 诊断命令

示例：

```bash
python scripts/diagnose_loss_balance.py \
  --config configs/baselines/unet.json \
  --batch-size 1 \
  --output runs/loss_diagnostics.csv
```

对 U-Net、SegFormer、DeepLab、SegNet、Swin-UNet 和 MAE 微调后的 Swin-UNet 都运行同一个命令。重点比较：

- `foreground_ratio`；
- `value_raw_*`；
- `value_weighted_*`；
- `logit_grad_norm_weighted_*`；
- `param_grad_norm_weighted_*`。

如果某个 weighted component 的梯度比其他项大一到两个数量级，那它就是优先考虑重新校准的对象。

## 结果记录方式

如果修改了 loss 配方，建议在结果里同时保留两个名字：

- `legacy_loss`: 旧的 `2*BCE + Dice + 10*Focal` 配方；
- `balanced_loss_v1`: 经过诊断后重新校准的配方。

这样比较会更诚实：核心问题变成“模型在同一个训练目标下谁更好”，而不是“谁拿到了对自己更有利的专属 loss”。

