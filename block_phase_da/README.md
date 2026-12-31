# 把连续小块交错送入 Depth Anything V2

这里用两条路径回答一个问题。输入小块和 DINOv2 特征完全相同时，把特征放回传感器的真实邻域再做 DPT 解码，能否减少分块深度突变，同时保留米制精度？

两个阶段都能独立训练、独立推理。先用 **同一份已有权重** 跑一次双阶段推理，再决定是否微调。保留整个 My_code_12 目录，本目录复用仓库原有的 DA、数据读取、相机校准、指标和图像导出。旧的训练入口和检查点保持原样。

## Stage 2 推荐起点

直接修改 [run_block_phase.py](run_block_phase.py) 顶部的 `SETTINGS`。默认入口为 `mode='sim'`，训练时设 `mode='train'`，填入已有 `checkpoint` 和训练、验证数据路径。下面给出 3672×5496、ViT-S、5090D V2 的建议起点，尚未在该卡实测峰值显存。

```python
stage=2, compare_stages=False, resume=False,
block_hw=[56,56], grid_xy=[9,6],
grouped_sampling=True,
random_local_decode=True, train_decode_windows=12,
decode_hw=[714,882], decode_overlap_hw=[112,112],
phase_micro_batch=4, decode_micro_batch=2,
precision='auto', attention_backend='sdpa',
checkpoint_activations=True, train_da='decoder',
```

| 设置 | 作用 |
|---|---|
| `grouped_sampling` | 训练和推理共同使用。True 把物理上相邻的小块成组交错，False 恢复旧版等间隔逐块交错。不会修改网络参数形状 |
| `random_local_decode` | 仅 Stage 2 训练生效。True 在完整编码后抽取有效 DPT 窗口，False 使用全图解码损失 |
| `train_decode_windows` | 每张图、每轮最多抽取的有效窗口数，要求正整数。可从 12 调至 8 提速或调至 16 增加监督范围。有效窗口不足时取全部有效窗 |
| `precision` | auto 在支持 BF16 的 CUDA 上选择 bfloat16，其余使用 float32。保存的 settings.json 记录实际精度 |
| `phase_micro_batch / decode_micro_batch` | 编码子图与解码窗口的并行批量。显存不足先减到 2 / 1，再试 1 / 1。两项均不改变采样数量 |

加载旧模型微调时保持 `resume=False`。脚本使用本次设置，打印加载参数量和布局变化。若目的为复现旧权重原输出，请将 `grouped_sampling=False`，恢复权重原有的 `block_hw`、`grid_xy`、`decode_hw`、`decode_overlap_hw` 及精度。原版本默认解码窗为 560×784、重叠 112、精度 float32。更换采样方式后建议先微调，再评估真实场景。

**完整性与开销**　默认全场保持 54 张 616×616 编码子图。解码窗由旧版 8×9 个调整为 6×7 个。训练选 12 个时，DPT 单次前向覆盖约 756 万窗口像素，旧版约 3161 万，窗口面积减少约 76.1%。这里包含窗间重复面积，不能直接推算端到端加速比。每轮仿真验证、实拍推理和额外训练集评价始终解码全部 42 个窗口，裁回完整 3672×5496。设置 `center_crop_hw` 后“全图”指用户指定的完整 ROI。

建议先做三个同起点对照。固定解码尺寸、微批次、精度、图像和种子，依次关闭两个开关、只开成组采样、两个都开。在相同训练步数下对比整图指标和 `history.jsonl` 的训练时间。若小目标、远处或稀疏真值精度变差，增加 K 或最后几轮用全窗微调。

## 1. 直接运行

用原 My_code_12 的 Python 环境，打开 [run_block_phase.py](run_block_phase.py)，修改文件顶部的 `SETTINGS`，直接运行这个文件。无需输入命令行参数。

| 目标 | 设置 | 需要的输入 |
|---|---|---|
| 先检查排列和坐标 | `mode='check'` | `val_y` 和 `val_depth`。只检查首对仿真图，无需权重 |
| 一次比较两个阶段 | `mode='sim', stage=1, compare_stages=True` | `checkpoint`、`val_y`、`val_depth` |
| 实拍推理 | `mode='real', compare_stages=True` | `checkpoint`、`real_dir` 与相机设置 |
| 同时验证仿真和实拍 | `mode='both'` | 上述两组测试输入，训练路径不用填 |
| 微调阶段 1 或 2 | `mode='train', stage=1` 或 `2` | 检查点、`train_y`、`train_depth`、`val_y`、`val_depth`。每轮跑实拍再设 `real_every=1` |
| 只跑选定阶段 | `compare_stages=False` | 仅评估 `stage` 指定的一路 |

`stage` 决定唯一的训练目标、主目录、最佳权重和学习率调度依据。`compare_stages=True` 只在仿真验证和实拍推理时增加另一种解码，复用同一次 DINOv2 编码。它不会同时训练两个模型，也不会加载两套权重。训练较慢时可关闭每轮双路比较，训练后用 `mode='both'` 打开。

仿真优先使用原始线性 float TIFF 与同名米制深度 TIFF。不要用展示 PNG 训练。实拍无标签的 uint16 TIFF 默认要求填写 `real_camera_profile`，或成对填写 `real_black_dn` 和 `real_dn_per_unit`。如有同条件暗场与平场，可选 `real_flat_correction=True` 并填写 `real_dark_tiff`、`real_flat_tiff`，此路径会覆盖手填 DN 和 profile。保持两阶段输入标定一致。仅复现旧版 uint16 比例时才打开 `allow_legacy_uint16`。

`center_crop_hw=None` 处理原尺寸。设置为 [高,宽] 后三类输入用同一中心裁剪方式，不做缩放。已经裁好的图像若无元数据，填写原始 `sensor_hw` 以及 `sim_origin_xy` 或 `real_origin_xy`，起点为一基 [x,y]。内部坐标为零基 [y,x]。坐标层沿用检查点设置，启用时使用完整传感器的坐标尺度。

## 2. 小块怎样进入网络

`block_hw=[56,56]` 是连续小块的高与宽，必须为 14 的整数倍。`grid_xy=[9,6]` 是横向与纵向的相位数。原版 `grouped_sampling=False` 按小块行号模 6、列号模 9 分配到不同子图。新版 `grouped_sampling=True` 先按连续的 2 或 3 块分组，再跨视场取组。每个轴按组长与相位数划分，尾组补齐。像素、绝对坐标、token 和逆排列都使用相同映射。

例如默认尺寸下，第 0 相横向和纵向在每张子图内均有 11 块，按 2+2+3+2+2 组织。以下编号从 0 开始。

```text
原版横向    0  9 18 27 36 45 54 63 72 81 90
成组横向    0  1 | 18 19 | 36 37 38 | 63 64 | 81 82
成组纵向    0  1 | 12 13 | 24 25 26 | 42 43 | 54 55
```

两轴均有 6/10 的块间过渡保留传感器上的直接相邻关系。该比例按块间过渡计算，不能解释为深度精度。组之间仍有空间跳跃。首帧 `sampling.json` 记录分组、索引和实际邻接比例。

以下为原版逐块交错。以 2×2 相位的 4×4 小块阵列为例。字母表示来源块，每个字母代表一片连续像素。

```text
传感器区域              phase 0       phase 1       phase 2       phase 3
 A  B  C  D              A  C          B  D          E  G          F  H
 E  F  G  H              I  K          J  L          M  O          N  P
 I  J  K  L
 M  N  O  P
```

对于 3672×5496，默认设置只在底部补 24 行、右侧补 48 列，得到 54 张 616×616 子图。每张由 11×11 个 56×56 小块组成，编码为 44×44 个 patch token。ViT-S 的四级特征均为 [B,1936,384]。有效像素全部参与，没有单点抽稀，也没有随机丢块。

- **阶段 1**　每张子图经过完整的 DINOv2 和 DPT，得到 616×616 深度图，按相位逆排列回填。在上面的原版排列中，DPT 会把 A 与 C 视为相邻块，可能产生拼接伪影。
- **阶段 2**　先将四级 patch token 分别回填。以 ViT-S 为例，每级有 263×393×384 个数。去掉完全由填充组成的 token，保留部分有效的边缘 token。DPT 在原图排列上看到 A 与 B 相邻。原版 DPT 不使用 CLS。按 `decode_hw=[714,882]` 和 `decode_overlap_hw=[112,112]` 划分真实邻域窗口，全部在 token 边界上取整，最后一窗贴边，用归一化余弦权重融合。输出裁回精确原尺寸。
- **交互范围**　DINOv2 的自注意力覆盖一整张子图的全部 token。54 张子图之间不共享注意力。第二阶段在真实邻域的 DPT 解码中融合不同相位。调大 `phase_micro_batch` 只会并行处理更多子图，不会扩大注意力范围。DINOv2 自带的位置嵌入仍按子图排列，传感器坐标层是另一条附加输入。

零填充部分不进入损失和评价，包含填充的边缘子图仍可能通过注意力影响有效区域。56×56 能保留局部连续像素，但跨越块边界的双螺旋信息仍会被分到不同相位。14×14 每块只有一个 token，不宜直接假设能保留超过 14 像素的完整 PSF。

### 训练抽窗和监督范围

每张图每轮先编码全部相位。按种子、轮次和原始帧序号对具有有效深度标签的 DPT 窗口无放回抽样。K 至少为 2 且存在上下或左右邻窗时，保留至少一对邻窗。抽样只使用有效掩码，不使用真值深度值决定模型输出。测试从不按标签筛选窗口。

训练时先把选窗索引映射回编码特征，只收集需要的四级 token，再调用 DPT。重叠像素按所选窗口的余弦权重之和重新归一化，未选窗口的权重不会把局部边缘压暗。每个覆盖像素只计一次 L1，边缘项仅使用两端均被覆盖且标签有效的相邻像素。随机损失是全图损失的近似，留出的窗口未参与融合，不能保证与整图损失相同。因此用全图验证 MAE 选择最佳权重和调整学习率。

训练进度中 `DPT 12/42` 表示当前更新选取的窗口数与全部窗口数。`history.jsonl` 中 `train.decoded_windows`、`total_windows` 和 `decoded_fraction` 按轮次累计，仅统计优化步骤前向，不含反向重算和额外预览。`full_preview_replays` 是额外全图预览次数。局部训练时预览会在参数更新后以 eval、无梯度方式重建一次全图。调速时可暂设 `train_save_every=0`。

## 3. 做一次公平对照

1. 先用 `mode='check'` 查看 `sampling/sim/sampling.png`。左侧绿色细框是第 0 相的采样位置，右侧是送入 DA 前的拼图。这里只对预览拉伸对比度。核对 `sampling.json` 的原点、尺寸、有效 token 数和 `pixel_roundtrip_exact`。正常运行也会检查每个输入集合的首帧。
2. 打开 `compare_stages=True`，让同一份已训练的 Tiles DA 权重在同一批数据上分别走两种解码，先不训练。查看 `test/stage_comparison.csv`、`*_stages.png`，并与原普通 Tiles 在同一 ROI、同一标定下的结果比较。用旧权重直接测试存在输入分布变化，不能仅凭这次结果淘汰一种结构。
3. 公平微调时，两个阶段分别从**同一初始权重**开始，保持相同训练/验证划分、种子、学习率、更新次数与精度。选择 `train_da='decoder'` 先只训练 DPT 和已有米制转换器。若用裸官方 DA 的零初始化坐标层，需用 `train_da='all'` 才会学习坐标。也可以阶段 1 的 best.pt 初始化阶段 2，设 `resume=False`。这是顺序微调。若两种路径的累计更新次数不同，精度差异还包含额外训练的影响。
4. 在相同图像上分别验证 28、56、112 像素块。记录补齐尺寸和每张子图 token 数，因为改变块大小也可能改变填充量。若已有 normal、clear、fixed、reverse 四组同场景测量，逐组替换 `val_y`，保持 `val_depth`、权重和坐标相同。比较正常编码优势及预测对编码变化的响应。仅凭更平滑的图像无法证明网络读出了双螺旋深度。

两个阶段都在传感器坐标系计算损失。局部训练仅监督本次选中的有效区域。L1 比较米制预测与真值，edge 项在横纵真实相邻且两端都有效的像素对上计算预测深度差与真值深度差的绝对误差。相位拼图内部的假邻接不参与损失。`train_depth_policy='ignore'` 排除超范围真值，`'clip'` 把有效正深度截到范围端点，NaN 和零不加入监督。测试精度始终统计范围内有效真值。

## 4. 看哪些结果

每次运行在 `output` 下创建带时间戳的目录。主阶段在 `test/` 和 `real/`，另一个阶段在其中的 `stage1/` 或 `stage2/`。训练时按 `epochNNN` 分目录。保存米制 float32 TIFF、PNG、可选 NPZ、逐帧 CSV 和汇总 JSON。

| 指标 | 用途 |
|---|---|
| `mae_m`、`accuracy_3pct`、`delta1` | 检查绝对深度。另看 `depth_bins.csv` 中每 0.1 m 的误差和样本数 |
| `seam_gradient_mae_m` | 跨小块边界的深度差与真值深度差之间的平均绝对误差 |
| `seam_flat_gradient_mae_m` | 仅统计真值深度差不超过 `seam_flat_m`（默认 0.02 m）的跨块邻接，重点观察同一表面上的假接缝 |
| `interior_flat_gradient_mae_m` | 同条件下块内误差，作为背景对照 |
| `seam_excess_m` | 跨块平均绝对深度跳变减去块内平均绝对跳变。两阶段均以采样小块网格为准，不单独统计 DPT 窗口边界 |
| `below_5m_fraction`、逐帧 `p05_m/p50_m/p95_m` | 实拍近距离塌缩诊断。没有实拍真值时不报告 MAE |

`stage_comparison.csv` 逐帧保留两行，最后两行为汇总。全局深度误差按有效像素汇总，接缝误差按有效邻接对汇总，无相应像素对时留空。优先检查阶段 2 能否同时降低平坦区域接缝误差并保住深度精度。若整张图趋于常数，跳变也会下降，应结合已知距离的目标、深度分位数和有效边缘判断。

## 5. 权重、训练和显存

- 支持 My_code_12 的 Tiles / Phase DA、含 DA 的 Joint 和全场参考块模型、本目录检查点及裸 DA 权重。只迁移对应 DA 主干、深度头和匹配的附加层，不调用旧校正分支。参数数量按 numel 打印，跳过项和原因见 `weight_load.json`。裸官方权重需正确指定 `encoder`、`da_model_type` 和 `metric_max_depth`。裸相对深度权重须先训练米制转换器。
- 每步编码一幅完整 ROI，反向一次。每轮保存 `epochNNN.pt`、按主阶段验证 MAE 更新 `best.pt`。严格续训设置 `resume=True`，`epochs` 为目标总轮数。若需要改变阶段、抽窗方式、启用时的 K、学习率或几何布局，设 `resume=False` 仅迁移权重。旧版检查点缺失成组和随机开关时，严格续训按原来的两个 False 处理。
- `train_save_every` 控制每轮首步和间隔步的训练整图预览，设 0 关闭。`save_every` 控制每隔几轮保存验证图，指标仍逐轮计算。`train_eval_every=0` 默认不额外遍历训练集。
- `phase_micro_batch` 和 `decode_micro_batch` 默认分别为 4 和 2。`checkpoint_activations=True` 用重算节省训练显存。支持的 CUDA 设备可试 `precision='bfloat16'`。第二阶段需要保存四级全场特征及窗口索引，减小微批次无法消除这部分开销。显存不足可先缩小 `center_crop_hw` 验证。`history.jsonl` 记录训练阶段的 CUDA 峰值分配和训练耗时。
- 仅在小尺寸测试时用 `grid_xy=[1,1]` 加一个完整解码窗核对原 DA。全分辨率单相 DINOv2 的自注意力开销很大。

在仓库根目录可选运行 `python -m unittest discover -s block_phase_da -t .`。测试使用随机初始化 ViT-S 和合成数据，不下载权重，也不验证实拍精度。
