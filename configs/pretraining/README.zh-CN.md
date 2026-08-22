# Mamba 图像恢复预训练配置说明

运行配置是 `mamba_restoration.json`。它必须保持为标准 JSON，因此不能直接写
`//` 或 `#` 注释；否则 Python 的 `json.load()` 会解析失败。本文件是完整字段字典，
`mamba_restoration.annotated.jsonc` 则是逐行中文注释版。训练时只能传 `.json`，
不要把 `.jsonc` 传给训练入口。字段默认值以 JSON 文件为准。

## 先区分 blur 与 corruption

- **blur（模糊）**：只指空间分辨率退化。当前包括全图 Gaussian blur 和局部
  Gaussian blur。
- **corruption（破坏或退化）**：总称，包含 blur、噪声、光度变化、矩形遮挡和
  条带遮挡。dataset 从 clean 图像复制出 corrupted 输入，模型用 corrupted 恢复 clean。

当前每种 corruption 都独立采样，因此一张图可能同时被模糊、加噪和遮挡，也可能
只触发其中一种。默认配置下一张图完全不触发任何 corruption 的理论概率约为 5.6%。
执行顺序是：

```text
resize clean image
  -> 全图 Gaussian blur
  -> 局部 Gaussian blur
  -> Gaussian 或 Poisson noise
  -> brightness/contrast jitter
  -> 矩形遮挡
  -> 条带遮挡
  -> clamp 到 [0, 1]
  -> 用 clean 的统计量同时归一化 corrupted 和 clean
```

## 模糊配置

| 字段 | 默认值 | 含义 |
| --- | ---: | --- |
| `blur_prob` | `0.5` | 每张图有 50% 概率做全图 Gaussian blur。它近似模拟轻微失焦、seeing 或低分辨率观测，但本身不是严格的光学模型。 |
| `blur_sigma` | `[0.2, 1.2]` | Gaussian 标准差的均匀采样范围，单位是 resize 后的像素。越大越模糊；全图和局部 blur 共用该范围。 |
| `local_blur_prob` | `0.2` | 每张图有 20% 概率额外做一次局部 blur；它与 `blur_prob` 独立，因此可能叠加。 |
| `local_blur_ratio` | `[0.1, 0.35]` | 被选中局部矩形占整图的面积比例，在 10% 到 35% 之间均匀采样。 |

需要注意，`blur_sigma` 是训练图像像素单位，不是角秒、波长或波前 RMS。它适合做
工程 baseline，但无法直接解释为具体望远镜像差；泽尼克方案用于补上这层物理解释。

## 噪声配置

| 字段 | 默认值 | 含义 |
| --- | ---: | --- |
| `noise_prob` | `0.5` | 每张图有 50% 概率加一次噪声。 |
| `poisson_fraction` | `0.3` | 条件概率：已经触发 noise 后，有 30% 使用 Poisson，70% 使用 Gaussian。因此默认有效概率分别为 15% 和 35%。 |
| `noise_std` | `[0.01, 0.05]` | Gaussian 噪声标准差，基于加噪前 `[0,1]` 灰度。`0.01`、`0.05` 分别约等于 8-bit 灰度的 `2.55/255`、`12.75/255`。 |
| `poisson_peak` | `[30, 100]` | Poisson 有效计数尺度。值越小，相对涨落越强；值越大，噪声越弱。它目前是模拟尺度，不应直接声称为真实光子数。 |

Gaussian noise 近似读出噪声或电子噪声；Poisson noise 近似光子计数涨落。两者只会
选择一个，不会在当前一次 `noise` 事件里同时叠加。

## 亮度和对比度配置

| 字段 | 默认值 | 含义 |
| --- | ---: | --- |
| `jitter_prob` | `0.3` | 每张图有 30% 概率同时采样亮度与对比度变化。 |
| `brightness` | `[0.8, 1.2]` | 整幅图的亮度乘数。`0.8` 变暗约 20%，`1.2` 变亮约 20%。 |
| `contrast` | `[0.8, 1.2]` | 图像围绕自身均值的对比度乘数，小于 1 压低对比度，大于 1 增强对比度。 |

`per_image` 模式不会分别标准化 corrupted 与 clean。实现先从 clean 计算一组均值和
标准差，再同时用于两者；否则 brightness/contrast 的差异会被归一化直接消掉。

## 遮挡配置

| 字段 | 默认值 | 含义 |
| --- | ---: | --- |
| `mask_prob` | `0.5` | 每张图有 50% 概率生成随机矩形遮挡。 |
| `mask_ratio` | `[0.05, 0.25]` | 所有矩形期望覆盖的总面积占比。矩形重叠时，实际覆盖率可能小于采样值。 |
| `mask_count` | `2` | 一次触发后生成的矩形数量。 |
| `stripe_prob` | `0.2` | 每张图有 20% 概率生成条带遮挡。 |
| `stripe_width_ratio` | `[0.01, 0.05]` | 每条遮挡宽度占对应图像边长的 1% 到 5%。 |
| `stripe_count` | `2` | 一次触发后生成的条带数量；每条以 50% 概率选择横向或纵向。 |

遮挡区域填入 clean 图像均值，而不是固定填 0。这能减少模型通过识别纯黑矩形边缘
走捷径的风险。矩形遮挡的主要作用是学习上下文补全；条带遮挡用于近似局部观测缺失
或读出异常。它们是表征学习 corruption，不应和光学像差混为一谈。

## 图像、归一化和训练字段

| 字段 | 默认值 | 含义 |
| --- | ---: | --- |
| `train_images` / `val_images` | `../unlabeled/...` | 无标注训练与验证图像目录。 |
| `image_size` | `1024` | 原图读入后统一 resize 的正方形边长。 |
| `crop_size` | `null` | 当前保留但不执行裁剪，以免只学习局部日面；实际输入仍为 `image_size × image_size`。 |
| `normalize` | `per_image` | 用每张 clean 图的均值和标准差同时归一化输入与目标。`fixed` 需要设置 `norm_mean/norm_std`。 |
| `base_channels` | `32` | LiteVMamba-UNet 第一层通道数，必须和后续分割模型一致才能迁移权重。 |
| `l1_weight` | `1.0` | 像素 L1 损失权重。 |
| `edge_weight` | `0.5` | Sobel 边缘 L1 损失权重。 |
| `laplacian_weight` | `0.2` | Laplacian 局部高频损失权重。 |
| `sample_interval` | `10` | 每 10 个 epoch 保存一次验证样例；第 1 轮和最后一轮也会保存。 |
| `sample_count` | `3` | 每次保存三组 clean/corrupted/reconstruction。 |

完整训练参数还包括 `epochs`、`batch_size`、`num_workers`、`learning_rate`、
`weight_decay`、`seed`、`device`、`pin_memory` 和 `grad_clip_norm`，语义与普通
PyTorch 训练一致。

## 如何调节强度

- 如果 reconstruction 很快学成输入复制：先提高 `mask_prob` 或
  `local_blur_prob`，不要一次把所有强度都拉满。
- 如果 reconstruction 只剩平滑日面：优先降低 `blur_sigma` 和 `mask_ratio`。
- 如果暗条边界明显消失：检查 `samples/`，并同时观察 `raw_edge`、
  `weighted_edge` 和下游分割 IoU，不能只看总 restoration loss。
- 比较不同 corruption 时固定数据 split、模型、epoch、优化器和分割微调设置，
  每次只改变一组退化，才能形成有效消融。
