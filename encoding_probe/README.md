# 双螺旋编码对照实验 · 第二步

先用 [My_code_11 的独立仿真入口](https://github.com/Gang-Qu/My_code_11/tree/main/psf_global_basis/encoding_probe) 生成测试组。这里用已经训练好的重建网络逐一推理，比较同一纹理、同一位置改变光学编码前后的预测。原始设置、训练脚本和正常运行的掩膜目录保持不变。

## 运行

打开 [run_evaluate.py](run_evaluate.py) 顶部的 `EVALUATION`，直接设置以下参数并运行该文件。请使用新进程，避免两个项目各自的 data.py 发生模块冲突。

| 设置 | 含义 |
|---|---|
| manifest | 复制第一步生成的 manifest.json 路径，保留其同级各实验目录 |
| checkpoints | 一个或多个 My_code_12 训练保存的完整 epoch_*.pt。每个条目设置独立名称。仅有 Global Basis PT 时可做第一步，无法评估已训练重建模型 |
| output_root | 新建时间目录保存结果 |
| inference_batch_size | 仅影响每批子图或窗口数，默认 1 |
| inference_precision | 默认 float32。CUDA 可选 float16 或 bfloat16，建议第一次用 float32 |
| save_predictions | 默认 False。开启后另存全分辨率米制 float32 TIFF，PNG 只作展示 |
| min_change_m / tie_m | 默认编码改变至少 0.10 m 才统计方向，预测变化不超过 0.01 m 记为未响应 |
| min_input_change | 默认 1e−6，光学输入差异的数值告警阈值，可按重复拍摄的噪声另行设定 |

支持 tiles、原 phase 以及 phase fusion。严格恢复权重、采样方式与网络结构，打印实际加载参数量，冻结网络。固定掩膜根据保存的种子和布局在实验结果目录独立建立，学习掩膜从检查点恢复。phase fusion 同次推理输出回填粗深度 coarse 和融合结果 final。单独的 DA 原始预训练文件没有任务训练得到的采样与深度头信息，不适合作此对照。

输入为第一步已生成的线性 float32 测量。网络只接收测量和采样几何。程序不做二次增益、逐帧归一化、重新缩放或裁剪。请尽量让输入几何和辐射范围与训练一致。若模型训练使用了额外相机变换，应先核对其线性输入含义。实验深度范围超出模型量程会报错。以往训练的裁剪和 phase 尺寸与本次不一致时注意日志提示。

## 先看哪些结果

1. 打开 `summary.csv`，先筛选 region 为 all。查看 measurement_mae 与 low_stimulus_groups。两种编码在输入上几乎相同，无法据此判定网络是否利用编码。`summary_with_contrast.csv` 仅汇总超过输入差异阈值的组，若无合格组则不生成。
2. 查看 basis_swap 和 measured。重点比较 farther、nearer 的方向准确率，检查两个方向是否都有效。看 centered_beta 和 delta_mae_m 判断变化量是否正确。多组随机种子与多个位置重复。查看 measured_basis 可区分真实核与同位置生成核的差别。
3. 查看自然场景 reverse、fixed、clear。反转后误差升高只说明测量变化影响了网络。只有预测方向、变化幅度和对新编码的误差共同改善，才支持模型跟随编码。固定深度下保留了位置像差。清晰图没有编码真值，对应的指标留空。
4. 对照 orientation 与 orientation_radial。若原组预测双向跟随而径向平均后明显下降，说明方向或其他非径向细节可能重要。径向平均也改变非对称性和局部结构，不能单凭这一项证明网络读取了双峰旋转角。
5. 比较相同输入的 tiles、phase、fusion 两个输出。粗深度也可能利用光学信息。看 final 比 coarse 是否更能响应编码，同时检查正常场景误差有无上升。

## 指标

定义 A 为正常组，B 为对照组。对每个有效像素，d = B 编码距离 − A 编码距离，r = B 预测值 − A 预测值。长度单位为米。所有指标在原分辨率计算。预览仅为显示缩小。

| 列名 | 计算或解释 |
|---|---|
| valid_pixels、changed_pixels | 有效像素数、其中 d 非零且绝对值达到阈值的像素数 |
| measurement_mae | 有效区内两幅线性测量的平均绝对差 |
| mae_a_m | A 预测对 A 真值的平均绝对误差 |
| mae_b_to_original_m、mae_b_to_code_m | B 预测分别对原始真值和新编码深度的平均绝对误差 |
| mean_abs_shift_m | 所有有效像素的平均绝对预测变化 |
| beta | Σ(d r) / Σ(d²)。接近 1 表示变化幅度整体一致，0 也可能是正负响应抵消 |
| centered_beta | 每一对先将 d 和 r 各自去均值，再计算上述斜率。排除整图共同漂移的影响。编码变化恒定时无定义 |
| direction_accuracy | 改变编码的像素中，预测同方向且绝对变化超过 tie_m 的比例 |
| unchanged_fraction、opposite_fraction | 未响应和反向响应比例，与方向正确率之和为 1 |
| delta_mae_m | 改变编码像素的平均 abs(r − d) |

各比例取值 0–1。β、变化幅度误差和方向统计只使用 changed_pixels。汇总按有效像素累加相应分子与分母，β 不做逐图算术平均。全局 β 可能受统一深度漂移影响，优先结合 centered_beta 和双向分组判断。若要估计跨场景稳定性，请按场景和种子查看 per_case.csv，邻近像素并非独立重复实验。

- `per_case.csv` 按模型、输出、场景或纹理、位置、对照组和区域列出结果，`summary.json` 与 `summary.csv` 同口径。
- center 是原始传感器中央一半宽、一半高，outer 是剩余有效区。这是位置分组，不能代替实测标定支持掩膜。farther/nearer 与中心/外围分组有交集，避免重复相加。
- 每个模型目录保存加载报告、独立掩膜缓存和每对的 PNG。上下两行是 A 和 B，含测量、编码深度、预测、有效区域及预测差。深度固定使用同一量程，测量显示窗为 0–1，真实浮点输入不截断。
- 在本目录运行 `python -m unittest discover -v` 可以检查严格加载、采样、几何和指标等逻辑。
