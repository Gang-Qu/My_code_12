# 用 Tiles 标定 Phase 深度，无需训练

**底图固定为原始 Phase。** 只从同一幅测量的 Tiles 结果中抽取米制参考点。输出 C、D、E 都从 Phase 的原始像素逐点计算。Tiles 的全图低频校正、窗口偏移校正和上一版 Phase 引导流程全部关闭。原版 [phase_guided_tiles](../phase_guided_tiles) 可继续独立运行。

## 使用

保留 My_code_12 仓库结构。新目录复用已有读取、评估和绘图工具。已能运行上一版时无需增加依赖。新环境按 [原依赖清单](../phase_guided_tiles/requirements.txt) 安装，注意保留所用 CUDA 对应的 PyTorch。

1. 打开 [run_calibrate.py](run_calibrate.py)，填写顶部 `phase_checkpoint`、`tiles_checkpoint`。各填一个 My_code_12 训练产生的完整 `.pt`，包含 `model`、`config`、`rule`。严格加载并显示实际参数量。网络保持 eval，不更新任何参数。
2. 选择 `mode='sim'`、`'real'` 或 `'both'`。仿真填 `val_y` 和 `val_depth`，分别为测量和同名、同尺寸深度真值目录。实拍填 `real_dir`。线性 float32 测量留空 profile，米制真值用 `depth_scale=1.`。
3. 实拍 uint16 优先设置经过核实的 `real_camera_profile`，或手动同时设置 `real_black_dn` 和 `real_dn_per_unit`。复现曾经使用的无标签 uint16 除 65535 时，留空标定参数并明确设 `allow_legacy_uint16=True`。仿真带 DN 元数据的 TIFF 需配套 `sim_camera_profile`。两套模型使用同一份线性测量。不要依据预览灰度判断实际曝光，检查 `diagnostics.json` 的 `signal_mean`、`ge_one_fraction`。
4. 全幅默认不缩放。若输入文件本身是裁剪图且未记录几何信息，填 `sensor_hw=[3672,5496]` 和一基的 `sim_origin_xy` 或 `real_origin_xy`。可设 `center_crop_hw` 统一中心裁剪。Tiles 和新版 Phase fusion 使用传感器坐标，legacy Phase 沿用原视场坐标规则。优先对齐各自训练时的裁剪与采样尺度。
5. 在 IDE 中直接运行脚本。输出位于本目录 `runs/calibrate_时间戳/`。初次生成固定掩膜会提示缓存缺失，掩膜按权重中的种子及网格规则生成，仅写入本次输出。

## 五组结果

| 组 | 图像 | 适用判断 |
|---|---|---|
| A | Phase 原始米制预测 | 结构基准 |
| B | Tiles 原始余弦拼接结果 | 米制参考和分块基准，未施加校正 |
| C | 对 Phase 做全图正斜率仿射校正 | 整体比例和零点有偏差 |
| D | 对 Phase 做全图单调分段线性校正 | 近远距离压缩程度不同 |
| E | 将 D 扩展为空间平滑变化的局部单调曲线 | 同一 Phase 数值在画面不同位置存在缓慢变化的米制偏差 |

### 校正如何计算

以 P 表示 Phase 预测，T 表示原始 Tiles，所有拟合只使用有效测量位置的正深度预测。默认间隔 7 像素取点，避免与 8×8 的交错周期同步。设某采样点各重叠窗口预测的总体标准差为 s，初始权重为 `1 / (1 + (s / 0.25 m)²)`。单窗点没有分歧证据，初始权重为 1。在 Phase 局部极差较大的物体边界进一步降低权重。边界降权仅用于拟合，原始 Phase 图没有平滑处理。

- C 拟合 `a P + b`，其中 a 为正数，b 的单位是米。用 Huber 损失降低异常参考点的影响。默认转折点为 0.20 m。
- D 在可靠 Phase 区间的 9 个节点拟合单调函数 `g(P)`。约束每段的斜率在 0.08 到 8 之间，稀疏段由 C 约束。区间取加权 0.5% 到 99.5% 分位，超出区间沿 C 的斜率延伸。
- E 在整幅视场布置独立的 3×4 控制网格。每个节点以重叠的三角权重收集附近参考点，拟合受 D 约束的局部曲线。每个像素取四个邻近控制节点对**该像素 Phase 值**的映射结果，按空间位置双线性加权。参考不足的节点使用 D。默认 E 相对 D 最多移动 0.35 m，不按 Tiles 边界分段。

三组校正的最后一步仅依赖 Phase、拟合系数和位置，没有将任何 Tiles 像素贴回结果。非负下限为 0，不用真值量程截断预测。原测量无效处保留 A。真值及其有效掩膜仅在五组重建全部完成后用于评分与显示。

**建议先看 D。** D 在全图使用同一条递增曲线，能保持 Phase 的前后顺序，零值截断处可能发生并列。E 只保证固定位置的映射单调，跨位置的相近深度可能交换顺序。若 E 引入缓慢变化的阴影或梯度，先降低 `local_limit_m` 或提高 `local_prior`。不建议将控制网格加密到与 Tiles 数量相同。

## 判读输出

- `sim/` 与 `real/` 都会生成 `frames/图名/comparison.png`、`zoom.png`、`calibration.png`、`metrics.json` 和 `diagnostics.json`。对比图中 `|E−A|` 表示校正量。实拍的 `|B−A|` 表示模型间分歧。两者均不是真值误差。设置 `save_depth_tiff=True` 可保存五组原尺寸 float32 米制深度。
- `calibration.png` 的横轴是原始 Phase，纵轴是 Tiles 参考值或校正后的深度。散点表示抽取的原始预测对，阴影为 E 的局部曲线范围。逐帧拟合状态、前后排序一致性、增益、偏置和回退原因见 `calibration_summary.csv`。
- 若有效参考不足、Phase 跨度低于 `min_phase_span_m=0.05` 或加权秩相关低于 `min_rank_corr=0.15`，则 C/D/E 保留 A。这些是可调整的保护阈值。两套模型排序一致也可能共同估错绝对深度。
- 仿真另存 `error.png` 和每 0.1 m 的 `depth_bins.csv/png`。`summary.csv/json` 汇总所有有效像素，`per_frame.csv/json` 按帧记录。比较 D、E 相对 A 的 MAE、RMSE、AbsRel、δ1/2/3、3% 准确率和深度跳变处梯度误差，同时对照 B 的数值精度。
- 实拍的 `seam_excess_m` 是窗口重叠中线附近的平均相邻深度变化减去侧带的变化。深度范围压缩也会降低该值，不能单独据此判断准确性。若 Tiles 在远处共同低估，或 Phase 丢失轮廓，单帧校正无法恢复缺失的信息。

在本目录执行 `python -m unittest discover -q` 可运行测试，不下载权重。测试包含非采样位置扰动、跨窗跳变、错误排序回退、坐标配准、仿真与实拍一致性及五组可视化。
