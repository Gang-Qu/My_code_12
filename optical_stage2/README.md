# 第二阶段 · 单帧测量的 DA 全图先验与局部 PSF 融合

入口为 [run_stage2.py](run_stage2.py)。这是一条独立的训练和推理路径。原有 Tiles、Phase、训练权重和第一阶段判别器保持不变。输入是一幅已经过相位编码的灰度测量。仅训练和仿真评价读取配对的米制真值。实拍推理无需真值、清晰图或逐深度 MAT。

第一阶段的平面二选一实验只能说明某些候选可以区分。第二阶段检验的是在同一幅多深度场景中，标定光学信息能否使逐像素预测优于同一套解码器关闭光学更新时的结果。

## 首次运行

用能运行 My_code_12 的 PyTorch 环境，同时安装 My_code_11 需要的 SciPy、h5py。无需 Triton。保留两个仓库的目录结构。所有手动设置集中在 [run_stage2.py](run_stage2.py) 顶部。建议先用少量独立样本检查路径与单位，再切换到全数据训练。

| 变量 | 设置 |
|---|---|
| `basis_dir` | 两仓库位于同一父目录且名称为 My_code_11 和 My_code_12 时留空。其他情况填含 run_basis.py 和 optical_stage1 子目录的绝对路径 |
| `checkpoint` | 生成仿真测量所用的 Global Basis 原始 .pt，须与第一阶段的 SHA-256 一致 |
| `probe_checkpoint` | [第一阶段](https://github.com/Gang-Qu/My_code_11/tree/main/psf_global_basis/optical_stage1) 生成的 probe.pt，仅用 psf 分支。正式训练推荐 depth_mode="full"、步长 0.1 m 的权重 |
| `da_checkpoint` | My_code_12 已经训练好的 DA .pt，含 model 和 config。填此项时不会加载官方权重 |
| `da_weights` | 没有 My_code_12 权重时将 da_checkpoint 设为空字符串，填入官方米制 .pth，设置 encoder 与 metric_max_depth，例如 Hypersim ViT-S 为 vits 和 20 m |
| `train_y`、`train_depth` | 仿真测量和同名配准深度目录。默认输入线性 float32 TIFF 和米制 TIFF，深度毫米时设置 depth_scale=0.001 |
| `val_y`、`val_depth` | 独立验证场景。用于选择 best.pt 与调节学习率，应另留最终盲测集 |
| `depth_min`、`depth_max` | 重建和监督的米制范围，默认 0.6–9。光学候选应在此范围内。DA 原模型的 metric_max_depth 保持其训练值 |
| `fusion_checkpoint` | 首次训练留空。测试和实拍填本阶段的 best.pt 或 epoch_XXXX.pt。只包含融合器，仍需配置上方的冻结权重 |

若现有 probe.pt 只用九个候选或仅覆盖 8–9 m，可以试运行流程，代码会提示范围稀疏。程序不会把稀疏候选伪造为 85 类。正式全场实验请先用匹配的 Global Basis 在第一阶段重新训练全范围 probe.pt，再从头训练融合器。

* `mode='train'` 每轮训练后验证，保存每轮融合权重和验证 MAE 最低的 best.pt。可用 `real_each_epoch=True` 同时重建 real_dir。训练时填写 fusion_checkpoint 会严格加载模型参数并重新建立优化器与学习率计划，适合微调。
* `mode='eval'` 仅读取 val_y、val_depth 和所需权重。可换成新的盲测数据目录。
* `mode='real'` 仅读取 real_dir 和所需权重。测量图已在外部转换为线性浮点时不再套用相机 profile。
* 直接在 IDE 运行脚本，无需命令行参数。输出按时间放入 `runs/fusion_*/`。默认一整幅图执行一次优化器更新。输入没有任何有效深度的训练帧会跳过。真值中的非有限、超范围和测量无效的像素均不计入损失与指标。模型只接收测量和传感器信息。

## 坐标与亮度

默认处理整个 3672×5496 传感器或权重中记录的实际尺寸。禁止预先缩放已编码图像。训练、验证、实拍共用 `center_crop_hw`。设为 None 使用全图，初次排错可在三种模式都使用 [768, 1024]。裁剪改变全局视场，正式全图实验应采用全图训练。

输入文件已经裁过且缺少 TIFF 原点信息时，设置 `sim_origin_xy` 或 `real_origin_xy` 为该文件左上像素在原传感器中的一基 (x,y)。程序叠加本次中心裁剪的偏移。每个光学窗口使用绝对坐标查询 Global Basis。窗口边界使用复制填充，最后不足一个步长时模板中心限制在 ROI 内。实拍和仿真使用相同的原生像素间距。

仿真推荐使用 linear 浮点 TIFF，`sim_camera_profile=''`。仿真 camera_uint16 需要相应的模拟 profile。实拍原始 uint16 使用 `real_camera_profile` 或同时填入标定得到的 `real_black_dn` 和 `real_dn_per_unit`，不要两种方式同时使用。无标签 uint16 默认拒绝，复现旧版整数归一化可显式设 `allow_legacy_uint16=True`。不要用不相关场景的分位数直接设定增益。线性值超过 1 的部分在预览中会发白，过曝需按原始相机饱和码判断。实际送入网络的线性测量不做逐帧 min–max。

## 模型计算

1. [overview.py](overview.py) 每幅图仅运行一次冻结的 DA。整幅测量按比例缩小至长边 672，使用原数据归一化和 DPT，取米制粗深度及预测头前的稠密特征。已训练的相对 DA 需要 My_code_12 保存的米制校准参数。旧 Phase 和 Tiles 检查点在这里复用 DA 主干及对应位置编码，原分块、掩膜和后处理头不参与本路径。
2. [calibrated.py](calibrated.py) 在原始分辨率上对重叠窗口进行第一阶段匹配。窗口大小由 probe.pt 读取。步长 stride 默认 64，需为 8 的倍数且不超过窗口宽度。每个位置保留所有候选分数、局部标准差及窗口覆盖比例。不会将独立窗口的最终深度直接拼接。
3. [fusion.py](fusion.py) 在原生 1/8 网格汇合 DA 深度、DPT 特征和每个 8×8 单元中的 64 个测量样本。基础分支学习 DA 先验的米制偏差修正。光学分支保留完整分布，提取期望深度、最高分、前两名差值、熵、对比度和边界信息。全图联合生成光学更新与边界细节，使用学习的采样偏移恢复到原尺寸。输出是连续米制深度。
4. 光学权重由有效测量覆盖率、局部对比度、归一化熵及学习的可靠性相乘，再由细节头调节。训练时对每个窗口计算第一阶段深度期望与全部有效深度像素之间的均方根误差 e，监督目标为 exp(−e / gate_tolerance_m)。默认容差 0.20 m。这样即使窗口深度均值恰好匹配，跨前景和背景的窗口也不会被视为准确的等深平面。真值只在损失中使用。门控权重不代表校准过的正确概率。

总损失包含融合结果的米制 L1、预测与真值水平及垂直相邻差分的 L1、关闭光学更新时的基础深度 L1、可靠性二元交叉熵。对应权重为 `depth_l1_weight`、`depth_edge_weight`、`base_weight` 和 `gate_weight`。默认冻结三个已有模型，仅优化融合器。ViT-S 和 85 个候选时训练参数为 50,260。默认 lr=3e-4，用验证集融合 MAE 调整 Plateau。默认 FP32，可在支持的 CUDA 设备上单独启用融合器 AMP，光学 FFT 和冻结 DA 保持 FP32。

## 速度、显存与缓存

以 3672×5496、128 窗口、步长 64、85 类为例，每帧有 58×86 个窗口。首次在独立 Python 子进程中按批查询 423,980 个 PSF，避免两个仓库的 data.py 冲突。只保留 64 维模板，FP32 约 103.5 MiB。坐标和尺寸相同的帧复用这张表。初次生成模板时有独立进度，后续训练不再反复运行 Global Basis。

`cache_optical=True` 按校正裁剪后的输入内容、传感器几何、光学权重和代码指纹缓存窗口分数，不保存真值。每张约 1.66 MiB，1300 张约 2.1 GiB。换 ROI、步长或权重会生成新缓存。缓存目录建议放 SSD。磁盘不足可设 False，仅保留模板。不会缓存完整逐像素 PSF 或全图 DPT 特征。显存不足先降低 `query_batch` 和 `optical_batch`，分别作用于首次模板计算和窗口推理。步长 32 可进一步测试，模板和窗口计算量约增至四倍，需重新训练融合器。

## 怎样判断是否有用

每轮查看验证目录中的 `comparison.json`、`per_frame.json` 和 `input_and_gate.json`。

| 名称 | 含义 |
|---|---|
| fusion | 完整重建结果 |
| without_optics | 同一融合模型关闭光学更新后的输出。保留 DA、原生灰度特征、尺度校正和学习的采样偏移 |
| da | 本次全图 DA 粗深度直接放大，不施加范围裁剪。与原先逐块运行 DA 的实验口径不同 |

优先比较前两行的 MAE、3% 准确率、0.1 m 区间和深度跳变处的梯度误差。该对照反映同一模型的推理增益，独立训练的无光学对照仍需另做实验。若只有相对于 da 的提升，不能将收益归因于 PSF。尤其检查 5–9 m、低纹理和稀疏标定四角。真实场景没有真值时不输出伪精度。

* `history.csv` 保存训练分项、耗时和三组验证 MAE。`metrics.json` 逐轮保留融合指标。默认每五轮及末轮输出融合的 `depth_bins.png` 和 CSV。
* `*_depth_m.tiff` 为未缩放 float32 米制预测。PNG 按整图显示测量、预测及可用真值，灰色表示无效真值。可选 `test_save_npz=True`。默认每轮导出验证图，调高 `test_export_every` 可降低磁盘消耗。训练预览为选定轮次首帧更新前的输出。
* `diagnostics/*_local_m.png` 为光学窗口期望，`*_gate.png` 为窗口权重，`*_optical_weight.png` 为 1/8 网格实际混合权重。亮度越高表示权重越大。`*_da.png`、`*_base.png` 与光学期望使用相同量程线性显示。诊断图保留各自计算尺度。
* `input_and_gate.json` 含输入均值、达到 1 的比例、有效像素比例、平均光学权重和完整重建相对于关闭光学更新的平均绝对变化。权重接近零时应检查光学模板、成像尺度和输入纹理。

在该目录执行 `python -m unittest discover -v` 可运行 CPU 合成测试。涉及 Global Basis 的测试使用并排的 My_code_11。测试覆盖真实 DA 架构的临时随机权重、第一阶段模板、坐标、遮罩、远距离平面数值精度、梯度、短程拟合、模型重载和实拍入口。合成测试不代表用户实测精度。
