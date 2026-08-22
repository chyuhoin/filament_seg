# 基于泽尼克像差的太阳图像恢复预训练设计

本文只给出研究与工程设计，不包含代码实现。它讨论如何把泽尼克多项式构造的
光学退化加入当前 `MambaRestorationDataset`，以及怎样把它组织成论文中可验证、
不过度宣称的实验故事。

## 1. 建议的论文主线

当前通用 corruption（Gaussian blur、噪声、光度变化、遮挡）主要提供工程上的
鲁棒性，但 Gaussian blur 只有一个各向同性的 `sigma`，无法描述像散、彗差、
球差等具有明确光学含义的非对称退化。泽尼克多项式适合在圆形瞳面上表示波前像差，
可以把随机模糊改写成一条可解释的物理前向过程：

```text
泽尼克系数
  -> 圆形瞳面上的波前误差
  -> 带相位误差的复数瞳函数
  -> Fourier 变换得到点扩散函数 PSF
  -> PSF 与原太阳图像卷积
  -> 额外退化的太阳观测图
  -> LiteVMamba-UNet 恢复原始观测图
  -> 迁移 encoder + bottleneck 到暗条分割
```

论文中更稳妥的表述是：

> 使用泽尼克多项式参数化的光学退化构造自监督恢复任务，使编码器学习对低阶
> 波前像差和常见观测噪声更稳健的太阳结构表征，并在小样本暗条分割上验证迁移收益。

不要表述为“从模糊图恢复真实无像差太阳图”。作为 target 的原始数据本身已经包含
真实仪器 PSF、大气 seeing、噪声和后处理影响。这里做的是：

```text
额外合成退化后的图像 -> 原始观测质量图像
```

因此它属于自监督的退化不变表征学习，而不是对真实无像差场景的严格反演。

## 2. 从泽尼克系数到 PSF

### 2.1 单位圆上的波前展开

在归一化圆形瞳面上令 `0 <= rho <= 1`、`0 <= theta < 2*pi`。采用明确写入
论文和代码的 Noll 编号与 RMS 归一化约定：

```text
W(rho, theta) = sum_j a_j * Z_j(rho, theta)
```

- `Z_j` 是第 `j` 个 Noll 编号的泽尼克基函数。
- 推荐令 `a_j` 的单位为 waves，即相对于工作波长的波数。
- 如果系数单位使用米，则相位应写成 `2*pi*W/lambda`；两套单位不能混用。

采用 waves 时，复数瞳函数是：

```text
P(rho, theta) = A(rho, theta) * exp(i * 2*pi * W(rho, theta))
```

`A` 是孔径振幅。第一版可以用理想圆孔：圆内为 1，圆外为 0。如果具体望远镜
存在中央遮挡或蜘蛛支撑，应在仪器参数可靠后加入，不能凭空设置。

### 2.2 从瞳函数计算 PSF

在非相干成像近似下：

```text
amplitude = FFTshift(FFT2(P))
PSF = abs(amplitude)^2
PSF = PSF / sum(PSF)
```

随后使用反射 padding，将 PSF 与 clean 图像卷积：

```text
degraded = convolve(clean, PSF)
```

必须保证：

- PSF 非负且总和为 1，避免无意改变总光度。
- FFT 后正确 `fftshift`，再以能量中心裁出奇数大小 kernel。
- 图像卷积不能直接使用无 padding 的循环卷积，否则日面边缘会绕回另一侧。
- pupil 网格需要过采样和 zero-padding，否则 PSF 中心及旁瓣会有明显离散误差。

### 2.3 PSF 尺度不是自动正确的

只计算泽尼克相位和 FFT，还不能保证 PSF 与 1024 像素太阳图的采样尺度匹配。
完整的仪器标定至少需要：

- 工作波长 `lambda`；H-alpha 数据可使用实际滤光器中心波长，不能仅因研究对象是
  暗条就默认所有图都是 656.28 nm。
- 有效口径 `D`。
- 图像的角分辨率 `arcsec/pixel`。
- 中央遮挡比例，以及是否已有重采样或重建处理。

理想圆孔第一暗环的角尺度约为：

```text
theta_Airy = 1.22 * lambda / D
```

再用像元角尺度换算成 PSF 的像素尺度。若这些元数据不完整，第一版应采用
“kernel-calibrated”方案：控制最终 PSF 的 FWHM 像素范围，并明确称其为
“Zernike-structured synthetic aberration”，而不是仪器严格仿真。

## 3. 第一版应使用哪些泽尼克模态

采用 Noll 编号时，建议第一版使用 `j=4..11` 的低阶像差：

| Noll `j` | 典型含义 | 第一版建议 |
| ---: | --- | --- |
| 1 | piston | 排除；只增加全局相位，不改变强度 PSF。 |
| 2, 3 | x/y tilt | 默认排除；对空间不变 PSF 主要表现为像移，不是希望学习的模糊。 |
| 4 | defocus | 使用；对应离焦。 |
| 5, 6 | 两个方向的 astigmatism | 使用；成对采样以覆盖随机方向的像散。 |
| 7, 8 | 两个方向的 coma | 使用；产生非对称拖尾。 |
| 9, 10 | 两个方向的 trefoil | 可使用，但强度应低于 defocus/astigmatism/coma。 |
| 11 | primary spherical | 使用；描述轴对称球差。 |

不同资料可能对同阶模态的正负号、水平/垂直名称使用不同约定。因此论文、配置与
实现必须同时声明“采用 Noll 编号”，不要只写“第 5 项”。

第二阶段才考虑 `j=12..21` 等更高阶项。一次加入太多高阶模态，会让任务变成难以
解释的任意模糊，而且 PSF 对 pupil 采样分辨率更加敏感。

## 4. 系数如何采样

### 4.1 推荐起点：固定总波前 RMS，再随机分配给各模态

对于采用 RMS 归一化的泽尼克基，可以先采样一组零均值原始系数 `b_j`，再把它们
归一到一个目标波前 RMS：

```text
raw_rms = sqrt(sum_j b_j^2)
a_j = b_j / raw_rms * target_rms_waves
```

这样每个样本的退化总强度由 `target_rms_waves` 明确控制，不会因为某次同时抽中了
较多模态而突然变得极强。建议先从以下范围做 pilot：

| 强度层 | 波前 RMS（waves） | 近似用途 |
| --- | ---: | --- |
| weak | `0.03 - 0.07` | 轻微额外退化。 |
| medium | `0.07 - 0.12` | 主训练范围。 |
| strong | `0.12 - 0.18` | 少量困难样本，不应占多数。 |

在小像差近似下，Strehl ratio 可用 Marechal 公式做检查：

```text
Strehl ~= exp(-(2*pi*sigma_waves)^2)
```

它适合作为强度 sanity check，不应在大像差时当作精确真值。实际范围最终应由
PSF FWHM、原始图像的成像质量和恢复样例共同校准。

### 4.2 成对模态应随机方向，而不是固定方向

像散、彗差和三叶像差各有一对正交模态。更自然的采样方式是先采样幅度 `r` 和
方向 `phi`，再分解到一对系数，例如：

```text
astigmatism: (a5, a6) = r_astig * (cos(2*phi), sin(2*phi))
coma:         (a7, a8) = r_coma  * (cos(phi),   sin(phi))
trefoil:      (a9, a10)= r_tre   * (cos(3*phi), sin(3*phi))
```

这会旋转 PSF 的像差方向，但不会旋转太阳图本身，因此不会破坏当前数据中已经确认的
暗条方向分布。

### 4.3 如果要声称模拟大气湍流

独立均匀采样低阶系数只能称为“泽尼克参数化像差”。如果论文要进一步声称
“Kolmogorov/von Karman 大气湍流”，就应根据 `D/r0` 和外尺度 `L0` 使用相应的
泽尼克系数协方差矩阵，联合采样相关系数，而不能仍然独立均匀采样。

这需要可靠的口径、seeing 或 Fried 参数估计。没有这些数据时，宁可保留较弱但准确的
“physically structured aberration”表述。

## 5. 建议的配置接口（仅设计，尚未实现）

为了保证 Gaussian 与 Zernike 的贡献可消融，建议让 blur 分支互斥选择，而不是默认
把两种 blur 叠加：

```jsonc
{
  "blur_policy": "categorical",
  "blur_none_weight": 0.2,
  "blur_gaussian_weight": 0.3,
  "blur_zernike_weight": 0.5,

  "zernike_mode_indices": [4, 5, 6, 7, 8, 9, 10, 11],
  "zernike_coefficient_model": "rms_normalized",
  "zernike_rms_waves": [0.03, 0.12],
  "zernike_strong_prob": 0.1,
  "zernike_strong_rms_waves": [0.12, 0.18],

  "pupil_size": 256,
  "pupil_pad_factor": 4,
  "psf_kernel_size": 65,
  "psf_boundary": "reflect",
  "central_obscuration_ratio": 0.0,

  "psf_scale_mode": "fwhm_pixels",
  "psf_fwhm_pixels": [1.0, 4.0],
  "wavelength_nm": null,
  "aperture_diameter_m": null,
  "pixel_scale_arcsec": null
}
```

这里建议二选一：

1. `psf_scale_mode=fwhm_pixels`：元数据不完整时使用，按最终像素 FWHM 校准。
2. `psf_scale_mode=instrument`：只有在 `wavelength_nm`、
   `aperture_diameter_m`、`pixel_scale_arcsec` 等参数可靠时使用。

配置中不能一边填写随意的仪器参数，一边在论文中称为物理标定。

## 6. 与现有 corruption 如何组合

建议把退化分成两个层次：

- **成像退化层**：none、Gaussian blur、Zernike PSF 三选一。
- **采集与缺失层**：Gaussian/Poisson noise、brightness/contrast、rectangle mask、
  stripe mask 继续独立采样。

主实验不建议让 Gaussian blur 和 Zernike blur 同时出现，因为两者叠加后难以判断
收益来自物理 PSF 还是单纯更强的低通滤波。若后续要研究复合退化，应作为单独消融。

在空间顺序上，应先做光学 PSF 卷积，再模拟传感器噪声：

```text
clean -> optical blur -> sensor noise -> photometric/readout corruption
```

这比先加噪再做 PSF 卷积更符合一般成像过程，因为后者会把读出噪声也一起模糊。
遮挡是否代表成像前遮挡还是数据缺失，需要按论文定义安排；当前矩形/条带遮挡主要是
表征学习任务，所以放在末尾即可。

## 7. 实现时的模块边界

未来真正编码时，建议新增独立模块，而不是把光学公式直接堆进 dataset：

```text
filament_seg/data/zernike_psf.py
  ZernikeBasis              # 生成并缓存 Noll 基函数
  ZernikePSFGenerator       # 系数 -> pupil -> PSF
  apply_psf_blur            # 带 reflect padding 的卷积
  measure_psf               # FWHM、centroid、encircled energy

filament_seg/data/pretrain_dataset.py
  只负责按概率选择 blur 类型并调用 generator
```

为了 1024x1024 训练的效率：

- 泽尼克基函数按 `pupil_size + mode list` 缓存。
- 可预先生成一个带系数元数据的 PSF bank，训练时随机抽取；这仍然是物理退化，
  不是 AI 数据生成。
- 如果在线生成，优先在 worker/CPU 侧生成小 PSF，卷积可在 tensor 侧完成。
- 验证集用 `seed + image_index` 固定系数和 PSF；训练集保持随机。
- 固定验证集最好额外保存 `zernike_val_manifest.json`，记录每张图的系数、RMS、
  PSF FWHM 和随机种子，保证论文复现。

## 8. 需要做的物理与数值验证

在正式训练前，至少检查：

1. `a_j=0` 时得到居中的理想圆孔 PSF，而不是随机偏移。
2. piston 改变不应影响归一化强度 PSF。
3. 单独改变 defocus、astigmatism、coma、spherical 时，PSF 形态符合预期。
4. PSF 总和接近 1，卷积常量图后中心区域亮度不漂移。
5. PSF centroid 接近 kernel 中心；否则会把像移混进恢复任务。
6. kernel 裁剪后保留足够能量，例如 encircled energy 大于 99%。
7. `float32` 下无 NaN/Inf，CPU、CUDA、MPS 的结果在容许误差内一致。
8. 反射 padding 后无明显边缘暗带或环绕伪影。
9. 验证集同一图片重复读取时，泽尼克系数和 degraded tensor 完全一致。
10. 可视化时同时展示 wavefront、PSF、clean、degraded、reconstruction，不能只展示
    最终恢复图。

## 9. 论文实验矩阵

所有分割实验必须保持相同的标注数据 split、分割 loss、训练 epoch、优化器和 metric。
主要比较建议为：

| 编号 | 预训练 | 目的 |
| --- | --- | --- |
| S0 | 无预训练 | 当前随机初始化 Mamba 分割 baseline。 |
| S1 | 通用 corruption restoration | 当前 Gaussian/noise/mask 方案。 |
| S2 | Zernike-only blur restoration | 验证物理像差预训练本身是否有用。 |
| S3 | Gaussian/Zernike mixture + 其余 corruption | 推荐完整方案。 |
| S4 | S3 去掉 Sobel/Laplacian | 验证边缘损失贡献。 |
| S5 | S3 加载 encoder_decoder | 验证 decoder 迁移是否真的有益。 |

报告分两层：

- 预训练层：validation restoration loss、L1、edge loss；条件允许时增加 PSNR、
  SSIM 和固定 PSF 强度分层结果。
- 下游层：best validation image-average mIoU、test image-average mIoU、F1、recall、
  前 50 epoch 的收敛速度，以及逐图 IoU 差值。

论文的主结论必须由下游分割指标支持。更低的 restoration loss 或更漂亮的恢复图，
不能替代暗条分割提升。建议至少运行 3 个随机种子并报告均值与标准差；如果预算有限，
至少对 S0、S1、S2、S3 做多种子比较。

## 10. 数据泄漏与公平性

- 先按观测时间划分 train/validation/test，再生成 corruption。
- 同一原始太阳图及其所有退化版本只能属于一个 split。
- 若无标注预训练数据包含下游 test 时段，应在论文中明确 transductive 设置；更稳妥的
  主结果是不使用测试时段的无标注图像。
- 比较 Gaussian 与 Zernike 时应匹配 PSF FWHM 或其他退化强度分布。否则
  “Zernike 更好”可能只是因为它更弱或更强。
- 预训练后主方案只迁移 `enc1..enc4 + bottleneck`，不要同时改变分割数据增强或 loss。

## 11. 第一版实施顺序建议

1. 收集实际波长、口径、像元角尺度、中央遮挡和已有重建流程信息。
2. 固定 Noll 编号及归一化约定，实现 `j=4..11` 的 unit test。
3. 实现 pupil/PSF 生成和 FWHM、能量、centroid 检查。
4. 先做 100 到 500 张图的 PSF 与 degraded 样例审查，确定 RMS/FWHM 范围。
5. 冻结一份确定性的验证 manifest。
6. 跑 S1、S2 的短预训练，确认模型没有输出平滑平均日面。
7. 再进行完整 S0-S3 下游分割比较。
8. 只有在 S2/S3 对下游 mIoU 和 recall 有稳定收益后，才扩展到高阶或空间变化 PSF。

## 12. 第一版暂不建议做的内容

- 不直接声称独立采样的泽尼克系数等价于真实 Kolmogorov 湍流。
- 不先做逐像素空间变化的 PSF；全图一个空间不变 PSF 更容易验证。
- 不把 tip/tilt 当作模糊加入主方案。
- 不同时引入高阶像差、振动、散斑、去卷积和复杂 detector model。
- 不根据下游 test 集反复选择泽尼克强度。
- 不把经过泽尼克退化的图像称为“生成的太阳图像”；它们是原观测图的物理退化视图。

## 参考资料

1. Noll, R. J. (1976). *Zernike polynomials and atmospheric turbulence*.
   Journal of the Optical Society of America, 66, 207-211.
   DOI: https://doi.org/10.1364/JOSA.66.000207
2. Löfdahl, M. G., et al. *Evaluation of Phase-Diversity Techniques for
   Solar-Image Restoration*. 文中使用泽尼克模态参数化太阳成像的波前像差：
   https://ntrs.nasa.gov/api/citations/19960014821/downloads/19960014821.pdf
3. Kahil, F., et al. (2024). *Determination of the SO/PHI-HRT wavefront
   degradation using multiple defocused images*. Astronomy & Astrophysics.
   https://www.aanda.org/articles/aa/full_html/2024/01/aa46019-23/aa46019-23.html

这些资料支持“泽尼克表示圆形孔径上的波前像差”和“太阳图像恢复中使用波前/PSF
参数化”的方法依据；具体系数分布仍需按本数据来源和仪器元数据校准。
