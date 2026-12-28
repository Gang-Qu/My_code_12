# Phase 引导 Tiles 的五组免训练对照

目标是检验 Phase 的相对结构能否缓解 Tiles 的接缝，同时保留 Tiles 的米制精度。只加载两套 My_code_12 重建权重，不需要 Global Basis、散斑 MAT、清晰灰度图或训练数据。原有脚本和配置保持原样。本目录依赖同一仓库的上级模块，请保留仓库结构。

## 直接运行

1. 在能运行 My_code_12 的环境中安装 SciPy（如已安装可跳过）。新环境可在本目录执行 `python -m pip install -r requirements.txt`。使用已有的 CUDA 版 PyTorch 即可。
2. 打开 [run_compare.py](run_compare.py)，只改文件开头的 `SETTINGS`。把 `tiles_checkpoint` 和 `phase_checkpoint` 分别指向两次训练保存的完整 `.pt`，包含 `rule`、`config`、`model`。不要填官方 DA 初始化权重。两套网络严格加载，打印实际加载参数量和总参数量，模式放反或结构不兼容时会停止并提示。
3. 选择 `mode='sim'`、`'real'` 或 `'both'`，填写下表中对应的目录。建议先分别用一张有远近交界的仿真图和一张实拍图核对输入。直接运行 `run_compare.py` 即可，无需命令行参数。

| 输入 | 在 SETTINGS 中填写 |
|---|---|
| 仿真线性 float32 TIFF | `val_y` 指向线性测量目录，`val_depth` 指向同名、同尺寸深度 TIFF 目录，`sim_camera_profile=''`。真值单位是米时 `depth_scale=1.`，毫米时填 `0.001` |
| 仿真 camera_uint16 | 填写生成该组带 DN 元数据的 TIFF 时所用的 `sim_camera_profile` |
| 实拍线性 float32 TIFF | 填写 `real_dir`，保持实拍相机配置为空 |
| 实拍原始 uint16 TIFF | 填写 `real_dir` 和 `real_camera_profile`，或单独设置经过核实的 `real_black_dn`、`real_dn_per_unit`、`real_white_dn`。手动模式没有平场校正 |
| 复现旧版实拍读法 | 仅对无 DN 标签的 uint16，留空 profile 和手动标定，明确设 `allow_legacy_uint16=True`，按默认值除以 65535。此开关也影响无标签仿真 uint16 |

不要同时设置实拍 profile 与手动参数。两个模型看见的是同一份线性测量，不对网络输入做逐图 min–max。仅 PNG 的测量预览按 P1–P99 拉伸。检查单帧 `diagnostics.json` 的 `signal_mean`、`ge_one_fraction` 和 `usable_fraction`，与训练时的线性输入比较。超过 1 的比例不等于传感器饱和比例。若 profile 把图像整体抬亮十倍，先核对 DN 换算，在同一输入标度内比较五组。

### 视场与采样

- 完整原图可用 `sensor_hw=None`、`center_crop_hw=None`。原始像素已裁剪又没有坐标元数据时，填写 `sensor_hw=[3672,5496]` 及 `sim_origin_xy` 或 `real_origin_xy`，后两项按传感器一基 `[x,y]` 表示文件左上角。可再用 `center_crop_hw=[高,宽]` 对测量和真值中心裁剪。保留 `expected_hw=None` 和 `resize_before_inference_crop=False`。
- Tiles 与新版 Phase fusion 使用绝对传感器坐标。旧版 Phase legacy 保留原模型的视场内坐标规则。若旧模型训练时使用特定裁剪，优先复现该视场，几何设置不同时会给出提示。
- `tile_hw=None`、`overlap_hw=None` 沿用 **Tiles 权重** 中的窗口和重叠尺寸。推荐两个方向均有足够重叠。窗口尺寸改变只影响 Tiles 及后续校正。Phase 的网格、方式、随机种子、可学习互换和修复头按 **Phase 权重** 恢复。固定掩膜在本轮输出的 `phase_masks/` 内按原规则生成，第一次提示缺缓存是正常现象。
- `device='auto'` 有 CUDA 时用 GPU。先用 float32 和两项 batch size 为 1 对照。显存允许时增加 `inference_batch_size` 或 `phase_batch_size`。CUDA 可选 `inference_precision='bfloat16'` 或 `'float16'`。稀疏偏差拟合在 CPU 上完成。

## 五组对照

所有实验共用一遍原始 Tiles 滑窗结果。B 单独增加一次全图低分辨率推理。D、E 共用同一遍 Phase 全视场重建。两套模型均为 eval，关闭梯度，仿真真值及其掩膜只用于评估和作图。

| 组 | 计算 | 主要问题 |
|---|---|---|
| A | 原始 Tiles，余弦权重融合 | 分块问题有多严重 |
| B | A 的原始窗口加全图低频校正，等效开启 `inference_global_depth` | 缩小全图带来的粗深度能否校正偏移 |
| C | 利用重叠像素的深度差中位数，联合求每窗一个米制偏差 | 整窗平移能否解决问题 |
| D | 依赖 Phase 相对深度的分段线性偏差，降低边界处的拟合权重 | 前景和背景需要不同的校正量吗 |
| E | 在 D 的目标中增加前后次序的软约束 | Phase 的稳定排序能否减少深度反转 |

B、C、D 均从未校正的 Tiles 出发。B 默认 `global_max_side=672`、`global_grid_hw=[2,3]`、`global_blend=0.5`。C 默认 `tile_bias_strength=1`。三组 C/D/E 默认限制单个偏差的绝对值不超过 0.5 m。D、E 不叠加 B 的全图米制预测。

### D 和 E 为什么能保留不同表面

记原始窗口深度为 Tᵢ(p)，p 为同一传感器像素。Phase 图按有效区域的 P5 和 P95 归一化到 [0,1]，对低反差图尝试更宽的百分位，再用带掩膜的局部均值抑制交错条纹，得到相对值 r(p)。每个窗口 i 在相对值轴上有 K 个等距控制点，默认 `phase_knots=8`。相邻控制点线性插值得到以米计的修正 bᵢ(r)。例如同一窗的近处可加 0.12 m，远处可减 0.08 m，无需把两个物体整体向同一方向移动。

D 在相邻窗口的重叠区最小化以下残差的加权 Huber 损失，并对控制点幅值和相邻差加入二次惩罚。

```text
eᵢⱼ(p) = Tᵢ(p) + bᵢ(r(p)) − Tⱼ(p) − bⱼ(r(p))
Z(p)   = A(p) + Σᵢ wᵢ(p) bᵢ(r(p))
```

wᵢ 沿用原始归一化余弦权重。拟合时在公共像素网格采样，默认步长 7，避免和 8×8 交错周期同步。3×3 采样邻域的相对值极差越大，拟合权重越小，避免把物体边界当成接缝。默认 `phase_blur_px=9`、`edge_sigma=0.10`、`huber_m=0.12`。求解后回到每个原始像素应用偏差，无需再跑重建模型。若图中细小物体被引导图抹掉，可对照尝试 5 像素均值核。

E 在水平或竖直方向寻找距离约 `order_span_px=48` 像素的稳定点对，要求两端可靠度均不低于 0.5，且相对值差至少 `order_min_phase=0.15`。按 Phase 排出近点 n 和远点 f，仅对 `max(0, Z(n) − Z(f))` 施加 Huber 惩罚，默认 `order_weight=0.04`。不要求两点达到某个任意的米制间距。正常米制输出保持 `phase_far_is_larger=True`，只有越大越近的输出才设 False。

**能力边界**　Phase 不提供绝对深度锚点。若所有窗共同把 8 m 估成 4 m，D、E 无法仅靠重叠恢复正确尺度。相同相对值的不同物体在同一窗内共用修正量。错误的纹理边界或排序也可能降低精度。只有一个窗口、缺少可用重叠或 Phase 缺乏反差时，D/E 回退到 C。没有可靠排序对或 D 已满足次序时，E 直接复用 D。

## 查看结果

每次创建 `runs/compare_时间戳/`，其中有生效设置和两份权重加载报告。仿真与实拍分开写入 `sim/` 和 `real/`。

| 文件 | 用途 |
|---|---|
| `frames/图名/comparison.png` | 同一米制色标对比 A–E，另列输入、Phase 相对结构、仿真真值或实拍绝对改变量以及窗口位置 |
| `zoom.png` | 默认在靠近中心的重叠区放大。青色线是重叠中线，黄色框为放大区域。可设 `zoom_origin_yx`，相对最终 ROI 的零基 [行,列] |
| `error.png` | 仅仿真，先计算原分辨率绝对误差再显示。`error_max_m=0.5` 只影响显示上限 |
| `metrics.json`、`diagnostics.json` | 逐图指标、窗口布局、重叠分歧、偏差系数、收敛状态、`order_pairs`、`reversed_fraction`、`mean_reversal_m` 和回退原因 |
| `summary.csv/json`、`per_frame.csv/json` | 五组整体统计与逐图统计 |
| `depth_bins.csv/png` | 仅仿真，按真值每 0.1 m 分箱，绘制 MAE、δ1、3% 准确率 |
| `A_depth_m.tiff` 至 `E_depth_m.tiff` | `save_depth_tiff=True` 时保存完整 float32 米制深度，3672×5496 的五张合计约 385 MiB |

先看仿真的 **D 对 C** 和 **E 对 D**。全部方法共享测量有效且真值有限、在 `[depth_min,depth_max]` 内的像素。总体按有效像素汇总，越界预测仍按实际误差计分。检查 MAE、RMSE、AbsRel、δ1/2/3、相对误差不超过 3% 的比例和有符号偏差。真值相邻差达到 0.1 m 的边界另算 `jump_gradient_mae_m` 和 `jump_abs_gradient_ratio`，后者接近 1 表示总体跳变幅值相近，不保证边界位置正确。

再看接缝。 `seam_excess_m` 为重叠中线附近法向相邻像素的平均绝对深度差，减去两侧匹配条带的对应均值。仿真要求三条带的对应像素对均有效且真值差不超过 `seam_flat_m=0.02` m。实拍没有真值，仅能排除无效测量。真实物体恰好跨缝也会影响这个数，负值不代表重建更准。若接缝减轻但深度 MAE 或真实边界误差增加，建议保留原基线，检查 Phase 条纹与排序再决定是否采用融合。

在本目录运行 `python -m unittest discover -q` 可执行无需外部数据的测试。受控样例验证算法和输入输出，实际增益需要用训练好的两套权重在独立场景上测量。
