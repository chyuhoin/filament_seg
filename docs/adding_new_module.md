# 添加第三个改进模块

以后添加下一个模块时，可以按这份清单走。

## 1. 添加模型

在 `filament_seg/models/` 下创建新文件，例如：

```text
filament_seg/models/my_new_module.py
```

模型应该遵循和现有模型一样的简单接口：

```python
logits = model(images)
```

对于二值分割，`logits` 的形状应该是 `(B, 1, H, W)`，或者是更低空间分辨率的预测图。共享训练器会在计算 loss 前把 logits 上采样到 mask 大小。

如果模型需要特征蒸馏或其他辅助 loss，尽量把这些逻辑放在模型外面；除非“输出这些特征”本身就是模型结构的一部分。

## 2. 注册模型

在 `filament_seg/models/factory.py` 里加一个分支：

```python
if model_name == "my_new_module":
    return MyNewModule(...)
```

不要把训练逻辑写进 factory。factory 只负责构建模型，以及必要时加载预训练权重。

## 3. 添加配置

复制 `configs/improvements/third_improvement_template.json`，然后修改：

- `experiment_name`；
- `model_name`；
- `notes`；
- 如果你给 `ExperimentConfig` 增加了模型专属字段，也在这里补上。

## 4. 跑 smoke test

长时间训练前，先跑一次最小检查：

```bash
python scripts/train_experiment.py \
  --config configs/improvements/<your_config>.json \
  --epochs 1 \
  --batch-size 1 \
  --no-predictions
```

## 5. 保持比较公平

除非被测试的新方法本身明确要求改变设置，否则 split、图像大小、归一化、loss 权重和指标都应该保持一致。如果确实改了某项设置，把原因写进配置里的 `notes` 字段。

