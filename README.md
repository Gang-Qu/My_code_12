# My_code_12 · DA、PSF-DPT、PSF-Corr、PSF-Lite 与 YOLO26-Depth 大图米制深度重建

输入一幅测量大图，输出同一坐标系的一幅米制深度图。默认后端沿用 My_code_10 的 Depth Anything V2 metric 架构，包括 DINOv2 编码器、原有位置编码和 DPT 深度头。默认使用官方 Hypersim ViT-S 权重。新训练默认使用全视场连续裁块、传感器绝对坐标和重叠窗口一致性监督。

## DA 双路 phase 融合 · 全分辨率训练与重建

用同一幅测量同时计算两类信息。DA 处理覆盖全视场的互补子图，负责估计大范围场景结构。原图分支保留探测器上的真实像素间隔，负责识别散斑方向、局部变化和相邻子图的深度分歧。两个分支共同训练，输入只有一张线性灰度测量。标定 PSF 用于前向仿真，重建时无需读散斑库。

### 直接运行

默认配置保留原版 DA 和 tiles。使用新版时在 [settings.py](settings.py) 的 `SETTINGS` 内修改已有项。使用同名测量和米制深度 TIFF，填好 `train_y`、`train_depth`、`val_y`、`val_depth`，运行 `python train.py`。

```python
depth_backend='da', da_model_type='metric', encoder='vits',
spatial_mode='phase', phase_arch='fusion',
training_input='raw', expected_hw=None, resize_before_inference_crop=False,
center_crop_hw=None, use_coordinate_prior=True,
phase_grid_xy=[8, 8], phase_mask_mode='fixed', phase_mask_seed=41,
phase_feature_channels=4, phase_fusion_width=24, phase_use_corr=True,
psf_corr_lags=[2, 3, 5, 7], psf_noise_floor=.01,
use_global_depth=False, use_refiner=False, phase_refine_rows=256,
batch_size=2, inference_batch_size=1, checkpoint_da_activations='auto',
lr_encoder=1e-6, lr_decoder=5e-6, lr_extra=1e-5, lr_phase_fusion=1e-3,
depth_l1_weight=1., depth_edge_weight=.1, phase_aux_weight=.1,
train_depth_policy='clip', report_test_endpoints=True,
profile_train_steps=3,
```

* **使用官方权重开始训练**时令 `checkpoint=None`，`da_weights` 填 ViT-S Hypersim 的 .pth。使用 relative 时改用 `da_model_type='relative'` 和 `relative_da_weights`。不要用光学标定上限覆盖官方模型的 `metric_max_depth`。
* **使用旧版 DA 整模型开始训练**时将 `checkpoint` 指向 epoch 的 .pt，设 `strict_weight_load=False`、`da_weight_priority=False`。如果只用 .pt，将对应的官方权重路径置空。旧 tiles 和新版 fusion 都使用全传感器坐标，可加载兼容的坐标层。旧版 phase 采用裁剪后坐标，迁移到 fusion 会跳过其坐标投影。初始融合修正为零，保留新坐标条件下 DA 的原始输出。实际载入的参数量、未匹配原因及来源记录在终端和 `weight_load.json`。
* **独立测试和实拍**时，`inference_checkpoint` 必须指向已经训练的 fusion .pt。运行 `evaluate.py` 或 `reconstruct_real.py`。独立推理的 `auto` 和 `checkpoint` 均回放训练时的 fusion 采样和裁剪。改变裁剪区域或分条行数时可显式设 `inference_geometry='settings'`，保留训练时的网格、掩码模式与种子。整图原点留空。若文件本身已被裁剪，给出 `sensor_hw=[3672,5496]` 及一基的 `sim_origin_xy` 或 `real_origin_xy`，已正确写入 TIFF 的元数据可直接用。输出 NPZ 的 `sensor_origin_yx` 为零基行、列，包含二次中心裁剪偏移。
* **量程**应与生成测量时的 PSF 范围一致。仿真使用端点核时可选上述 `clip`。保留原训练方法请用 `ignore`。仅对测量有效的有限正深度做训练裁边，原始 TIFF、筛帧条件、量程内测试指标均不改变。详见下文的越界监督。
* **旧版设置**仍可通过 `phase_arch='legacy'` 使用。fusion 支持 fixed 和 regular，拒绝 learned、prepared、缩放、旧 refiner 与 tiles 的全图约束。切回 tiles 时同时将 `phase_arch` 还原为 `legacy`。学习掩码实验保留在旧版，`lr_mask=0` 现在冻结当前开关并跳过代理梯度计算，独立推理需包含所学开关的整模型。

### 数据流与计算尺寸

```mermaid
flowchart TD
    Y["探测器测量 Y · 3672 × 5496"] --> P["8 × 8 互补分组"]
    P --> DA["共享 DA ViT-S · 每次 2 张子图"]
    XY["传感器绝对坐标"] --> DA
    DA --> D["子图深度 · 去掉右下补边"]
    DA --> F["DPT 中间特征 · 32 → 4 通道"]
    D --> Z["按采样坐标回填 Z₀"]
    F --> R["按相同坐标回填 F"]
    Y --> O["原始间距高频与方向相关"]
    XY --> M["跨子图融合 · 1/4 尺度"]
    Z --> M
    R --> M
    O --> M
    M --> C["全分辨率逐像素深度修正"]
    R --> C
    O --> A["多方向相对强度修正"]
    XY --> A
    A --> S["最终米制深度"]
    C --> S
    Z --> S
```

1. **采样和 DA。** [采样器](sampling.py) 将 3672×5496 拆成 64 张 459×687 的子图。DA 在右下补到 462×700，每张得到 33×50 个空间 token。传感器位置先加文件与裁剪偏移，再按完整传感器高宽归一化到 [−1,1]，由 14×14 投影加到图像 token。位置编码可独立关闭。互补分组仍按当前 ROI 起算。
2. **特征回填。** [DPT](da_vendor/depth_anything_v2/dpt.py) 正常预测深度，同时提供最后一次上采样前的特征。ViT-S 每张为 32×264×400，先经 1×1 卷积压到 4 通道，再按 DA 原有双线性网格上采样和去补边。[model.py](model.py) 使用同一逆置换回填粗深度和每个像素的 4 维特征。真实相邻像素可以来自不同子图，补位不参与监督。
3. **原图光学线索。** 在未交错的测量上计算局部去均值和能量归一化。默认 [SparseCorrelation](psf_correlation.py) 在 2、4 像素两种尺度，对每个间隔计算水平、垂直、两条对角线的相关性，得到 32 个相关通道和 1 个能量置信通道。相邻瓣间距为 10 像素时，水平与垂直方向由尺度 2、间隔 5 覆盖。按实测间距选择间隔，对角线间距按每个坐标轴计算。
4. **跨子图融合。** [phase_fusion.py](phase_fusion.py) 在回填后的空间平面，按 4×4 格保留 16 个高频样本和 16 个深度偏差，加入粗深度均值、DPT 均值特征、原图相关、绝对坐标。默认共 72 通道，在 918×1374 上压到 24 通道。三个 3×3 空洞卷积的膨胀率为 1、2、4，仅这三层就覆盖 15×15 个格。融合特征上采样后与每个像素自己的 DPT 特征、灰度高频、粗深度及局部偏差共同预测修正。
5. **方向修正。** 在 1/4 尺度对各方向的局部相关做 5×5 均值，减去同尺度、同间隔的四方向均值，再按各通道共同的局部均方根归一化并乘能量置信度。由小型卷积结合传感器位置预测第二个修正项。圆斑、线形和不对称响应仍能使用主分支的完整相关输入。未假定某个方向一定对应某个距离。设 `phase_use_corr=False` 从头训练可关闭两处相关输入，保留高频及跨子图融合。

最终输出为 **Z = Z₀ + ΔZ融合 + ΔZ方向**，输出单位为米，未按真值量程硬裁边。训练损失为 **L = w₁ MAE(Z,GT) + wₑ MAE(∇Z,∇GT) + w₀ MAE(Z₀,GT)**。默认权重为 1、0.1、0.1，梯度损失只对原图中两端有效的水平或垂直相邻像素计算。用 `phase_aux_weight=0` 可对照关闭粗深度监督。模型没有使用实拍真值或在线 PSF 梯度投影。

### 速度、显存和验证

* 默认 ViT-S 加坐标层 24,935,617 个参数，融合新增 5,537 个。处理 3672×5496 时，回填 4 个通道的单份特征约需 154 MiB（FP16）或 308 MiB（FP32）。这里只统计这一个张量。训练还需要索引、反向缓存、优化器和工作区。
* `batch_size` 控制同时送入 DA 的子图数，默认 64 张分成 32 批，一整帧计算一次损失和参数更新。显存有限先改成 1，保留激活重算。融合头默认每次输出 256 行，先向两侧多读 84 行再舍弃边缘，保证分条不额外产生接缝。可改为 128 或 512，需为 4 的倍数，0 表示整图。此处只重复计算上下文，不会重复计分。原 `tile_hw`、`overlap_hw`、`tile_bias_strength` 和 `lr_mask` 不参与 fusion。
* 查看 `phase_training.jsonl` 的 `phase_base_l1`、`depth_l1`、`phase_correction_mae_m`、`depth_edge`、实际更新数和梯度裁剪比例。前两项分别是修正前后的有效像素 MAE，第三项是整图平均绝对改变量。`profile_train_steps=3` 会在 `train_timing.jsonl` 记录训练环节耗时，CUDA 环境还记录 `peak_allocated_mib`。整轮计时见 `epoch_timing.jsonl`。
* 核对主实验时保持相同的 DA 初值、网格、种子、训练样本和测试集。先比较 legacy 与 fusion，再分别关闭相关特征或粗深度监督。除整图 MAE、3% 准确率外，重点检查 `detail.jump_gradient_mae_m`、`detail.jump_abs_gradient_ratio` 与 `detail.other_gradient_mae_m`。真实平面上的条纹和灰度纹理误判需要在同一曝光处理下另行检查。

**全尺寸运行检查。** CPU 双线程，FP32，随机初始化的 DA ViT-S 与 3672×5496 合成帧，fixed 8×8，微批 2，启用激活重算和 256 行融合。一次整图推理产生 3672×5496 有限浮点数，进程峰值约 2.96 GiB。独立的一次训练检查包括全图前向、掩码损失、反向和 AdamW 两个修正头的更新，进程峰值约 4.13 GiB。CPU 进程内存与 GPU 显存不可换算。这两次只检查运行能力。小图测试还覆盖分条与整图的结果和梯度、不同裁剪原点、非整除尺寸以及从训练权重重放实拍入口。

### 合成对照的结果与局限

运行 `python check_phase_fusion.py` 可复现下表。不下载权重，冻结随机初始化的 ViT-S 编码器，训练 DPT、坐标层及可选融合层。固定网格 4×4，图像 96×128，单个子图仅有 6 个 DA 空间 token。每个种子训练 120 步，验证 8 帧独立纹理的正交双点台阶，种子 41、17、83。为单独比较架构，两组都关闭粗深度辅助损失。DPT 学习率 1e−4，新增融合层学习率 1e−3。真实深度是 2 m 或 5 m，各占一半。每个位置若恒定预测 2–5 m 内任意值，验证 MAE 都是 1.5 m。

| 三组均值 | 整图 MAE (m) | 边界带 MAE (m) | 平面 MAE (m) | 远近平面均值差 (真值 3 m) | 跳变处梯度幅值比 (理想 1) |
|---|---:|---:|---:|---:|---:|
| 旧版 phase | 1.5884 | 1.5217 | 1.5954 | −0.0056 m | 0.0202 |
| DA 双路融合 | 0.6847 | 1.2749 | 0.6211 | 2.5201 m | 0.0378 |

这个实验表明原图分支可以利用两种方向显著不同的光学线索。边界带指 11×11 邻域存在深度台阶的像素。跨过真实台阶的单像素梯度幅值仍偏小，同一平面上相邻像素的平均梯度误差从 0.0634 m 增至 0.0835 m。需要特别检查实拍台阶模糊、纹理串扰和远处弱散斑。实拍 PSF 会随场点和深度连续变化，以上结果无法估计真实精度。

## 先用已有 DA 权重检查实拍接缝

原版 DA 和原有权重接口保留。先固定实拍、曝光换算、窗口和权重，在 [settings.py](settings.py) 中设 `inference_checkpoint` 为已有的 DA 整模型 `.pt`，`inference_geometry='checkpoint'`，`report_tile_consistency=True`。使用同一张图运行两次 [reconstruct_real.py](reconstruct_real.py)，两次设不同的 `output` 目录。

| 对照 | `tile_bias_strength` | `tile_bias_limit_m` | 目的 |
|---|---:|---:|---|
| 原结果 | 0 | 0.5 | 复现原有窗口融合 |
| 校正 | 0.5 | 0.5 | 施加一半的估计偏移，每窗实际调整不超过 0.25 m |

[偏差校正](tile_bias.py) 比较左右、上下邻窗在**同一批传感器像素**上的预测。对窗口 i、j，令 dᵢⱼ = median(zⱼ − zᵢ)，按重叠像素数加权，联合最小化各对窗口的 (bᵢ − bⱼ − dᵢⱼ)²。每个连通区域的窗口偏移均值为零，限制最大改变量并避免负深度。按原余弦权重把偏移量加回整图。每窗只推理一次，无需训练新参数。无重叠时无约束可用。

比较 `tile_consistency.json → per_image[].bias_fit` 中的 `mean_abs_median_before_m` 和 `mean_abs_median_after_m`。原来的 `local`、`corrected` 仍指可选全图分支校正前后，均在本次偏移求解之前。接缝减小只说明相邻窗口更一致。若整个画面都偏远、偏近，或线性亮度尺度与仿真不符，仍需检查同一已知距离的平面和相机标定。尤其不要把未标定的 `dn_per_unit=6000` 当作实拍与仿真的固定换算系数。

## 确定仿真量程后再选择越界监督

My_code_11 的 Global Basis 和 Field Learning 前向仿真按 PSF 权重中的 `depth_range_m` 处理有限正深度。默认连续查询，深度步长大于零时还会量化。以标定范围 0.6–9 m 为例，越界发光像素仍贡献光强，先把查询距离限制在两端，再按所在位置使用相应 PSF。保存的 `depth_gt` 仍是几何变换后的米制原值。非零光强源的无效深度会触发仿真数据检查，不能拿 0 作近端。

| 数据集真值 (m) | 0.2 | 0.6 | 3.24 | 9 | 12 |
|---|---:|---:|---:|---:|---:|
| 连续查询的 PSF 深度 (m) | 0.6 | 0.6 | 3.24 | 9 | 9 |
| 默认 `train_depth_policy='ignore'` | 排除 | 0.6 | 3.24 | 9 | 排除 |
| 可选 `train_depth_policy='clip'` | 0.6 | 0.6 | 3.24 | 9 | 9 |
| 常规训练集复测、测试集指标 | 排除 | 计入 | 计入 | 计入 | 排除 |

这里的仿真逻辑可核对 [Global Basis 的 PSF 查询](https://github.com/Gang-Qu/My_code_11/blob/main/psf_global_basis/field_project.py#L53-L76) 及 [输出保存](https://github.com/Gang-Qu/My_code_11/blob/main/psf_global_basis/field_scene.py#L390-L404)。另一个 [Coefficient Field 仿真入口](https://github.com/Gang-Qu/My_code_11/blob/main/psf_coefficient_field/field_scene.py#L239-L255) 单独使用 near 或 far 模型时会拒绝其量程外的发光像素，不能假定所有脚本都会按边界近似。

在 [settings.py](settings.py) 中单独修改 `train_depth_policy`。适用于原始测量 `training_input='raw'` 的 tiles 与 phase。只改变优化时的监督和训练预览，不重写原始 TIFF，不强制截断模型输出。零、负数、非有限深度和无效测量仍排除。开启裁边时，若线性 TIFF 带有 `optical_config_v1.depth_range_m`，训练会核对它与 `depth_min/depth_max` 一致。没有该记录时请核对生成仿真的 PSF 权重。

* `min_train_depth_percent=80` 仍按原始量程内比例筛帧，至少有一个可监督的量程内像素。希望纳入更多混合区域时可下调该比例。训练预览的 `previews.jsonl` 记录 `train_clipped_pixels` 与 `train_supervised_pixels`。
* `report_test_endpoints=True` 在留用测试帧的 `metrics.json` 单独汇总 `out_of_range.below/above` 的像素数及到对应端点的 MAE。无样本记为 null。常规 MAE、δ₁、3% 准确率与 0.1 m 分箱均只统计原量程内点，预测值不裁边。
* 建议固定模型初值和数据划分，单独对照 ignore 和 clip。若端点误差变小，同时量程内临近两端的分箱精度下降，说明有边界偏置。实拍可用已知距离的同一标靶对比量程内外。12 m 和 20 m 在仿真中都用 9 m 的核，这个实验无法验证 12 m 与 20 m 之间的分辨能力。

## PSF-DPT · 保留 DA 的多尺度特征解码思路

默认 `depth_backend='da'` 仍是原版 Depth Anything V2。以下配置在 [settings.py](settings.py) 原有字段上修改，运行 [train.py](train.py)。新架构与官方 DA / PSF-Corr 权重形状不同，从头训练。之后独立评估或实拍时，将 `inference_checkpoint` 指向本次训练保存的 `checkpoints/epoch_*.pt`。

```python
depth_backend='psf_dpt',
checkpoint=None, freeze_encoder=False, freeze_psf_dpt=False,
spatial_mode='tiles', training_input='raw', use_refiner=False,
tile_hw=[588, 812], overlap_hw=[140, 140], use_coordinate_prior=True,
psf_dpt_width=32, psf_dpt_use_corr=True, lr_psf_dpt=3e-4,
train_depth_policy='ignore', report_test_endpoints=True,
tile_bias_strength=0., use_global_depth=False,
```

[PSF-DPT](psf_dpt.py) 默认含坐标层共 **3,763,612** 个参数。原版 DA 用 DINOv2 和 DPT。新模型用卷积保留原生散斑的短距离信息，在最粗一层用自注意力联系同窗内较远的区域。默认输入的尺寸变化如下，省略批次维，维度按通道、高、宽排列。

| 位置 | 尺寸 | 计算 |
|---|---|---|
| 测量与浅层 | 1×588×812 → 32×294×406 | 2×2 像素重排成四通道，卷积提取特征 |
| 1/4 | 64×147×203 | 加入全传感器绝对坐标和可选的多方向局部相关特征 |
| 1/8、1/16 | 128×74×102 → 256×37×51 | 逐级下采样，保留各级跳连 |
| 1/32 | 256×19×26 → 494×256 | 四层四头自注意力，只在当前窗口内计算 |
| 解码 | 1/16 → 1/8 → 1/4 → 1/2 → 16×588×812 | 逐级融合深层与对应浅层特征，去掉右下补边 |
| 回归 | 1×588×812 | 卷积和 Softplus 输出连续正深度，单位 m |

PSF-Corr 先算粗分箱期望，再上采样并用有限残差细化。PSF-DPT 直接恢复多通道特征，原分辨率回归头独立预测深度。训练时 1/4 分辨率的 43 类分箱仅通过辅助损失影响共享特征，推理时跳过分类头。保留平坦区域、边缘、多尺度、配对纹理和重叠一致性监督。可设 `psf_dpt_use_corr=False` 从头训练对照组。可选全图分支缩小图像后改变了采样间距，跳过原生间距的相关计算。

[合成自检](check_psf_dpt.py) 用 2 m 与 5 m 正交双点核生成独立训练和验证纹理。CPU、FP32、学习率 3e-4，每组 240 次更新，种子 41、17、83 的平均结果如下。边界带定义为 11×11 邻域内存在深度跳变。

| MAE (m) | 整体 | 边界带 | 平坦区 |
|---|---:|---:|---:|
| PSF-Corr | 0.1667 | 0.7189 | 0.0329 |
| PSF-DPT | 0.1648 | 0.4863 | 0.0869 |

这个简化实验中边缘更准，平坦区误差增大，整体接近。它没有覆盖真实 PSF、噪声、光照或遮挡。选模型请同时查看固定测试集整图 MAE、真实跳变、平面误差和接缝。速度与显存请在目标 GPU 上运行 [benchmark_depth.py](benchmark_depth.py)。

**训练开销。** 同一台双线程 CPU，两个 588×812 窗口，FP32，预热 1 次后取 3 次参数更新的中位数，不含读盘和整图评估。PSF-DPT 的最后几级要在大空间尺寸上处理多通道特征，因此参数量小也可能更慢。宽度 16 是速度对照，尚未验证其精度，修改宽度需要重新训练。

| 后端 | 参数量 | 秒/更新 |
|---|---:|---:|
| PSF-Corr | 379,051 | 1.44 |
| PSF-DPT，宽度 16 | 961,316 | 4.51 |
| DA ViT-S | 24,935,617 | 6.39 |
| PSF-DPT，宽度 32 | 3,763,612 | 9.90 |

## PSF-Corr · 减少灰度纹理在深度图中的假边缘

旧模型的末端直接读取灰度图，在平面上的图案边界处也可能画出深度台阶。新模型独立提取场景亮度和散斑方向线索，最后只从融合特征修正深度。模型学习的是单幅线性测量与深度的关系，不需要在训练循环里调用 PSF 生成器。默认含坐标层共 **379,051 个参数**。

### 首次训练

同步更新本仓库代码，保留本机数据路径。在 [settings.py](settings.py) 的 `SETTINGS` 内修改已有项，运行 `python train.py`。仓库默认仍为 DA。选中下列配置时无需 DA、YOLO 权重，旧 PSF-Lite 权重也不能用于这个新模型。

```python
depth_backend='psf_corr', checkpoint=None,
spatial_mode='tiles', training_input='raw', expected_hw=None,
tile_hw=[588, 812], overlap_hw=[140, 140], batch_size=2,
freeze_encoder=False, freeze_psf_corr=False, use_refiner=False,
lr_psf_corr=3e-4, use_coordinate_prior=True, use_global_depth=False,
psf_texture_weight=0., train_prefetch=True, tile_mmap=True, tile_read_mode='bands',
```

先确认启动行显示 `backend=psf_corr`。独立测试与实拍时将 `inference_checkpoint` 指向本次训练的 `checkpoints/epoch_XXX.pt`，分别运行 `evaluate.py` 和 `reconstruct_real.py`。训练加载同模型时检查分箱、深度上下限、通道宽度和相关偏移顺序。权重加载会报告已加载的参数量和总参数量。

### 从单帧测量到连续深度

| 环节 | 默认每窗形状 C×H×W | 实际计算 |
|---|---|---|
| 亮度分支 | 1×588×812 → 16×147×203 | 4×4 均值提取低频场景信息，保留原始亮度尺度 |
| 散斑分支 | 49×147×203 → 16×147×203 | 16 个归一化高频样本、1 个局部能量特征、32 个方向相关特征 |
| 位置和上下文 | 32×147×203 → 64×74×102 → 128×37×51 | 融合两支，叠加传感器坐标，逐级扩大感受野。最深层汇总整窗上下文 |
| 粗深度 | 43×147×203 → 1×147×203 | 解码特征在 43 个深度中心上预测概率，以加权均值输出米制粗深度 |
| 精细化 | 1×147×203 → 1×588×812 | 每个输出像素学习如何加权附近 3×3 个粗深度，再加连续残差。引导特征包括最大分箱概率，该值未经置信度校准 |

[相关特征](psf_correlation.py) 先减去 15×15 局部均值。令余量为 r、局部均方为 E、噪声尺度为 σ。高频通道为 r / √(E + σ²)，能量特征为 E / (E + σ²)。`psf_noise_floor=.01` 使用输入线性强度单位，需根据实际信噪比核验。它和旧模型的 `psf_lite_contrast_gain` 相互独立。

在 2 和 4 像素两种尺度上，从同一中点两侧对称取样，计算水平、垂直、两条对角线的局部相关性。默认 `psf_corr_lags=[2,3,5,7]` 对应单轴间距 4、6、10、14 和 8、12、20、28 像素。对角方向的两个轴分别使用这个间距。实际双瓣间距若集中在别的范围，应先用实拍点阵核对。相关特征也会受到场景纹理和噪声影响，不能把最大相关方向直接等同于深度。

[深度头](psf_corr.py) 默认在 0.6 到 9 m 每隔 0.2 m 设置一个分箱中心。相邻中心的概率可以连续变化，最终预测不取整，默认细化残差限制在 ±0.1 m。若修改深度范围，检查 `psf_depth_bins` 和间距。奇数尺寸保留原边界。

### 训练监督和对照实验

保留原始米制 L1、深度梯度误差和重叠窗一致性项。[新增损失](psf_losses.py) 在 `tile_training.jsonl` 中记录未加权的分量，训练 `loss` 为加权总和。测试 `loss` 沿用整图 L1 和梯度误差。比较新旧模型应查看同一批图的 `mae_m` 和 `accuracy_3pct`。

| 训练项 | 权重设置 | 含义 |
|---|---|---|
| `flat_l1` | `psf_flat_weight=.3` | 邻接两点的 3×3 有效真值极差都不超过 `psf_flat_threshold_m=.02` 时，惩罚预测与真值的梯度差。保留真实缓坡 |
| `multiscale_l1` | `psf_multiscale_weight=.25` | 在 4×4 与 16×16 区域比较预测和真值的平均距离，按有效面积加权 |
| `bin_ce` | `psf_bin_weight=.1` | 每个有效真值向相邻两档按距离投票，混合深度区域保留多峰监督，只在四分之一分辨率计算分类损失 |
| `texture_l1` | `psf_texture_weight=0.` | 可选。同一几何、同一相机和同一 PSF 下改变物体纹理并重新仿真，约束两帧对应窗口在全图校正前的预测一致 |

**普通单套数据保持配对关闭。** 有第二套测量时可试 `psf_texture_weight=.1`，把 `psf_texture_y` 指向另一套同名测量，`psf_texture_depth` 可填与 `train_depth` 相同的路径。仅使用共同有效像素，要求对应真值和传感器坐标相同。该选项增加读盘和一次局部前向，不影响独立推理。不要用相邻场景、简单复制的测量或仅在成像后贴上纹理的图像。

若整块距离偏移明显，可单独比较 `use_global_depth=True`。整图缩小后只提取场景特征，关闭该尺度的散斑特征，避免把缩小后的间距当成原传感器间距。原尺寸窗口仍走两支。开启后要整读图像，机械硬盘上建议先跑关闭全图约束的基线。

### 能验证什么

运行 [check_psf_corr.py](check_psf_corr.py) 对照旧版增益 4 与新模型。两个模型训练时使用同一批随机纹理，2 m 与 5 m 分别对应两种正交双点方向，双点间隔 10 像素。下表为 CPU FP32、每组 360 步、随机种子 41、17、83 的平均结果，单位为米。

| 简化合成实验 | PSF-Lite | PSF-Corr |
|---|---:|---:|
| 未参与训练的双区域窗口 MAE | 0.2648 | 0.1295 |
| 单一深度平面，原对比度 MAE | 0.1400 | 0.0626 |
| 单一深度平面，四分之一对比度 MAE | 1.4929 | 0.5289 |
| 完全无纹理平面 MAE | 1.5345 | 1.5005 |

该间距恰好在采样范围内。种子 83 的双区域误差从 0.2400 上升至 0.2803 m。无纹理时两个深度输入相同，平均绝对误差理论下限为 1.5 m。实拍效果和收敛速度仍需独立验证。建议固定场景划分和输入尺度，同时比较 `detail.other_gradient_mae_m`、`detail.jump_gradient_mae_m` 与整图 MAE，防止单靠抹平真实边缘降低平坦区误差。

## 机械硬盘训练与 PSF-Lite 收敛排查

更新时同步下载 [train.py](train.py)、[train_filter.py](train_filter.py)、[tile_input.py](tile_input.py)、[model.py](model.py)、[psf_lite.py](psf_lite.py) 和 [settings.py](settings.py)，保留自己的路径。以下选项都放在 Python 文件中。旧版 `epoch_003.pt` 可原样评估。

### 先判断瓶颈

1. 运行 [benchmark_tile_io.py](benchmark_tile_io.py)。它用训练路径抽查 6 组通过筛选的文件，轮换三种方式首读的顺序，核对坐标、测量、真值和有效掩膜逐值相同。看 `actual` 和 `first_p50`，后者只统计每张最先执行的方法，仍受操作系统缓存影响。可把脚本顶部的 `SAMPLE_PAIRS` 和 `MAX_ATTEMPTS` 调大。
2. 运行 [benchmark_depth.py](benchmark_depth.py) 看显卡上同尺寸合成训练步的中位时间。此项排除取图、预览、评估。比较时保持 `tile_hw`、宽度和 AMP 设置相同。
3. 真实训练设置 `profile_tile_steps_per_epoch=10`，检查第二轮 `train_timing.jsonl` 中第 2 至 10 批。首批通常有整帧预览。若怀疑后台线程和主线程互相影响，可临时设 `train_prefetch=False` 对照。同步计时本身有开销，完成后恢复 0。

若一轮 816 批、`training=3369` 秒、`tile_prepare=3135` 秒、`read_wait=80` 秒，每批分别约 4.13、3.84 和 0.098 秒。旧版有三个容易混淆的地方。

- `mapped_updates=816` 说明旧版训练走了内存映射。对宽 5496 的 float32 图，读取一列窄窗口，相邻两行起点相差 21984 字节，机械盘遇到冷页时可能非常慢。这个间距不等于磁头每行必然寻道一次。
- 若开了预取，取块在后台进行，`read_wait` 只统计主线程等下一批就绪的时间。不能从 3369 秒直接减掉 3135 秒来估计 GPU 耗时。若预取关闭，取块和打开文件都占用主线程，此例合计约 3215 秒。新版 `input_blocked_s` 按实际开关记录显式输入耗时。
- `training` 不含整图预览、权重保存、验证和训练集回测。查看 `epoch_timing.jsonl` 的 `total_s`、`seconds` 和 `train_prefetch`。以该轮日志为准。

| 配置 | 适用情形 |
|---|---|
| `tile_mmap=True, tile_read_mode='bands'` | 新默认。按缺失行的连续区间批量读取测量和标签，复用重叠行。全幅 3672×5496、每帧两窗、掩膜充足时，一对水平窗口通常合计 2 次读取约 24.66 MiB，竖直满步长通常 4 次约 43.44 MiB |
| `tile_mmap=True, tile_read_mode='mmap'` | 原映射路径。SSD 或已在内存中的数据可能更快 |
| `tile_mmap=False` | 强制整帧。适合对照。压缩文件、相机 DN 校正、全图监督等需要额外处理的输入会自动整读 |

新版本保留 `mapped_updates` 统计局部读取批数，准确模式见 `tile_read_batches`。行带的 `bands_bytes`、`bands_read_calls` 只统计应用请求的像素字节和逻辑读取次数，不含文件头、整图预览和系统预读。每轮仍按原规则打乱场景、变化窗口。

### 为什么 1300 张最后只有 816 步

`dataset_audit=False` 关闭详细审查，仍会筛除不合格帧。默认要求所选 ROI 真值中至少 80% 的像素有限、为正且落在闭区间 [0.6, 9] 米，同时至少有一个有效监督像素。预训练或更换后端不影响筛选。第一轮显示 `scan=已扫描/候选总数`、`skipped` 和实际训练 `step`。原图 tiles 模式下查看运行目录的 `train_filter.json`，可以逐张检查低于范围、高于范围、无效值等计数。开启完整审查时看 `depth_range_audit.json`。

`cache_train_filter=True` 仅在原图 tiles、关闭详细审查且无相机配置的训练中复用 `output/.train_filter` 下的筛选摘要。第一次仍整读。相同输出根目录下再次启动时，文件路径、大小、修改时间、状态变更或创建时间以及筛选参数都匹配才复用。不保存图像或裁剪结果。若替换数据且手动保留了文件元信息，可设 False 强制重查。若希望保留部分越界的训练图，先检查跳过原因。`min_train_depth_percent` 同时影响测试集，不宜在比较模型时改变它。

### 验证深度是否趋于常数

- 启动行 `[model]` 指明实际模型、设备、可训练和总参数量及每组学习率。默认小模型应为 `backend=psf_lite class=PSFLite trainable=349,314/349,314`。其专用学习率为 `lr_psf_lite`。训练用 `checkpoint` 只加载权重，会重新初始化 AdamW、调度器、梯度缩放器及采样轮次。复核原第三轮 0.796 m 时请把同一权重设给 `inference_checkpoint` 并直接运行 `evaluate.py`，保持验证路径和筛选、裁剪条件不变。
- `tile_training.jsonl` 中的 `loss` 是训练过程中窗口批次的总损失均值。测试 MAE 用轮末权重、整图重建和所有有效像素计算。先对比训练 `depth_l1`、`mean_tile_pred_std_m`、`mean_tile_gt_std_m` 和 `mean_tile_bias_m`。标准差只对每个窗口内部有效像素计算，然后对窗口和批次平均。若真值有起伏而预测长期接近常数，检查输入是否保留了散斑对比度。若两者都接近零，先查采样内容。检查 `grad_clipped_fraction`、`nonfinite_grad_norms` 和 `optimizer_skipped` 是否异常。
- 小模型新增可选项 `psf_lite_contrast_gain`，默认 0 与旧版一致。先独立试 4。编码器读入 `y + g × (y − mean15(y))`，15×15 局部均值按真实邻域计数。细节解码器继续读原始测量。保留直流分量，避免逐块归一化。高频噪声和裁块边缘也可能放大，需同时检查实拍与重叠误差。
- 直接运行 [check_psf_contrast.py](check_psf_contrast.py) 可复现简化实验。每批更换随机纹理，2 米和 5 米对应不同方向的双点，左右类别随机交换。CPU FP32、360 步，种子 17、41、83，增益 0 的留出窗口 MAE 分别约 1.500、1.500、1.500 米，增益 4 分别约 0.354、0.200、0.240 米。该任务简化了光学模型，无相机噪声，仅说明原网络可能忽略弱方向线索。真实精度要在独立场景上验证。
- 默认两个窗口来自同一帧。若不同场景间的绝对偏差波动大，可单独试 `tile_accum_steps=4`，每帧一批时跨四帧取平均梯度再做一次裁剪和更新，末组按实际批数归一。默认值 1 保持原行为。816 批对应 204 次更新尝试。日志的 `updates` 保留旧的训练批数口径，实际调用优化器次数看 `optimizer_steps`。增加累积次数后也应按相同优化器更新数比较，避免将更新次数减少误判为收敛变差。

## 800 张全视场数据如何先测速度

可直接从单通道测量训练 [PSF-Lite](psf_lite.py)。在 [settings.py](settings.py) 的 `SETTINGS` 中修改已有项，保留自己的数据路径。默认后端仍为 DA，切换小模型只需修改 `depth_backend` 并核对以下值。更新旧目录时请同时更新 [tile_input.py](tile_input.py)、[train.py](train.py)、[model.py](model.py) 等本次变更的文件。

```python
depth_backend='psf_lite', checkpoint=None,
psf_lite_width=16, lr_psf_lite=3e-4,
freeze_psf_lite=False, freeze_encoder=False,
spatial_mode='tiles', training_input='raw',
tile_hw=[588, 812], overlap_hw=[140, 140], batch_size=2,
use_coordinate_prior=True, use_global_depth=False, use_refiner=False,
train_prefetch=True, tile_mmap=True, tile_read_mode='bands',
profile_tile_steps_per_epoch=10,
```

运行 `python train.py`。无需下载 DA 或 YOLO 权重。训练时 `checkpoint` 可改为相同宽度的 PSF-Lite 检查点以初始化权重，优化器和轮次重新开始。独立测试和实拍请设置 `inference_checkpoint` 为训练目录下的 `checkpoints/epoch_XXX.pt`，再分别运行 `python evaluate.py` 和 `python reconstruct_real.py`。不允许直接用随机小模型做独立推理。

### 光学线索和网络结构

相位编码让深度影响局部模糊的形状、方向与尺度。输入来自同一相机，网络可以直接学习灰度邻域、视场坐标与米制深度的关系。[PhaseCam3D](https://github.com/YichengWu/PhaseCam3D) 展示了相位编码单帧深度重建的思路。本实现借鉴 [GuideDepth](https://arxiv.org/abs/2203.04206) 的原图引导解码和 [NAFNet](https://arxiv.org/abs/2204.04676) 的乘法门控，自行实现并沿用原仓库的测量值和监督接口。

| 步骤 | 默认单窗口特征 C×H×W | 保留的信息 |
|---|---|---|
| 原始测量 | 1×588×812 | 线性强度，保留原像素间距 |
| 2×2 邻域重排和 3×3 卷积 | 4×294×406 → 16×294×406 | 四个相邻像素立即混合，同时加入这一小格的传感器坐标。四个位置不会分开独立预测 |
| 编码器 | 32×147×203 → 64×74×102 → 128×37×51 | 5×5 逐通道卷积、门控和残差，最深层的膨胀率为 1、2、1，覆盖较大散斑 |
| 解码器 | 64×74×102 → 32×147×203 → 16×294×406 | 通道投影、双线性上采样和同尺度跳连 |
| 细节修正 | 1×588×812，与原灰度拼为 2 通道，再经 8 → 1 通道 | 预测残差，加到粗输出后用 softplus 得到正的连续米制深度。未强制裁到训练深度范围 |

训练仍使用有效像素米制 L1、相邻像素深度差损失和重叠区一致性损失，默认权重为 1、0.1、0.05。测试保持全分辨率，按传感器绝对位置推理，重叠区使用归一化余弦权重融合。奇数宽高只在底部或右侧复制一个像素完成重排，输出恢复原尺寸。保留 `phase` 接口，建议先用连续 `tiles`，以免把紧邻的散斑结构拆开。

**可辨识性有限。** 局部空间不变且核能量归一时，一块常量灰度区域的内部卷积仍是相同常量。纹理不足时，局部观测可能无法决定绝对深度。DA 的预训练先验在这类区域可能有优势。若小模型边缘清楚但整块偏深或偏浅，第二组实验可打开 `use_global_depth=True`，观察低分辨率全图约束能否减少跨窗偏差。全局缩小会改变散斑尺度，需独立验证。若仿真很好而实拍整体偏差大，请优先检查下节中的黑电平、平场和曝光尺度。

### 哪部分花了时间

以 800 张均通过筛查的 3672×5496 图为例。一次更新处理同一帧的两个重叠窗口。普通轮约 800 次更新，共 1600 个训练窗口。全图推理每张需要 8×8 个窗口。默认每轮第 1、200、400、600、800 步各重建一张整图预览，另有 320 个推理窗口。验证每张再增加 64 个。每第五轮额外回测完整训练集时再增加 **51,200** 个窗口。这个额外回测只能解释特定轮次变慢。

| 观测 | 解释和调整 |
|---|---|
| `epoch_timing.jsonl` | 每轮记录 `total_s` 和互斥的 `seconds.training/preview/checkpoint/validation/train_eval/real/other`。训练含输入等待，预览单列。计时从进入该轮开始，排除启动检查 |
| `training_host_s` | `read_wait` 为主线程等待，`tile_prepare` 为选窗、读取映射页和组批耗时。预取时后者在工作线程执行，可与 GPU 和等待时间重叠，不能再累加到总耗时 |
| `mapped_updates` | 实际使用局部读取的批数。无筛查缓存时通常从第二轮开始有值。比较不同模型时应对齐轮次和缓存状态 |
| `train_timing.jsonl` | `profile_train_steps=10` 同步计时前 10 次更新。查看第 2–10 步的 `forward`、`backward`、`optimizer` 与 `loss`，定位后设回 0 |
| `preview`、`validation` 或 `train_eval` 过长 | 可分别试 `train_save_every=0`、`inference_batch_size=2`、`test_save_npz=False`、`fast_reconstruction_export=True`、`train_eval_max_frames=16`。最后一项只缩减训练集回测样本。验证仍覆盖所有合格测试帧 |

原流程每轮整读约 129 GB 的未压缩 float32 测量和深度数据。现在线性、连续、可映射的单通道 float32 TIFF 和米制 float32 TIFF 在通过筛查后按需读窗。预取在后台准备下一批窗口，保留相同顺序、掩膜和坐标。预览、评估、全图监督、压缩文件、DN 标定和需要转换的输入仍整读。网络盘随机读较慢时可用 `tile_mmap=False` 做对照。

运行 [benchmark_depth.py](benchmark_depth.py) 可在本机比较五个后端。固定同一组合成重叠窗口，随机初始化，包含损失、反向、梯度裁剪和 AdamW，排除数据读取和整图评估。CUDA 默认预热 5 步、统计 20 步并报告峰值已分配显存。未安装 YOLO 依赖会跳过该项。一次双线程 CPU 实验中，预热 1 步后 3 步中位数为 PSF-Lite 1.20 秒、DA ViT-S 6.17 秒，含坐标投影分别为 349,314 和 24,935,617 个参数。本次另用双线程 CPU 比较两种小模型，输入为两个 588×812 窗，FP32 下 PSF-Lite 和 PSF-Corr 分别为 1.18 秒和 1.48 秒。GPU 时间与真实数据精度须另外测量。

建议保留相同场景划分、窗口数、重叠区、输入尺度与验证频率，同时比较同更新次数和同训练时间的结果。检查独立场景的 `mae_m`、`accuracy_3pct`、`detail.jump_gradient_mae_m`、分距离误差以及 `tile_consistency`。后者只能检查窗口间一致性。实拍还需用已知距离的平面和深度台阶分别检查整图偏差及边界位置。

## 实拍过亮与分块偏差的排查

建议先固定同一份训练权重和同一批场景，比较实拍强度，再单独打开全图约束。以下设置均可在 Python 文件中修改并直接运行。更新旧项目时请一并下载 [global_depth.py](global_depth.py) 与 [tile_consistency.py](tile_consistency.py)。

### 1. 对比仿真和实拍的测量值

直接运行 [compare_measurements.py](compare_measurements.py)。只需改脚本顶部 `COMPARE` 中的路径，默认沿用 [settings.py](settings.py)。不需要权重、GPU、深度真值或同名配对。建议先取 20 张，核实处理方式后用 `None` 统计全部。

```python
sim_dir=r'D:\simulation\linear',
real_dir=r'D:\camera\scenes',
sim_camera_profile='',
real_camera_profile=r'D:\camera\calibration\camera_profile.json',
max_files_per_group=20,
```

- 输入线性 float32 仿真时 `sim_camera_profile` 留空。若改用带 DN 标签的 `camera_uint16`，填生成这些图时使用的同一份 JSON，文件校验值须一致。请勿修改原标定文件。
- 实拍目录只放场景原始灰度 TIFF。给定实拍 JSON 后，常规未标记 uint16 会同时报告原始读取 `real_legacy` 和标定读取 `real_profile`。没有 JSON 时可以留空，同时填 `real_black_dn` 和 `real_dn_per_unit` 进行手动对照。若使用 JSON，两个手动参数都设为 `None`。
- 各组都走重建读取路径，保留相同 ROI 和坏点处理，在 DA 三通道标准化前统计。不会逐图或逐窗归一化。带有 DN 标签的文件不能按 legacy 读取。

在 `output/measurement_comparison/时间戳/` 查看 `per_file.csv`、`summary.json`、`distributions.png`。每张图给出均值、标准差、极值、P1/P5/P50/P95/P99、中心与边缘均值等。汇总对各帧的同一指标取中位数。所有 fraction 取值为 0 到 1。

| 字段 | 含义 |
|---|---|
| `all` / `usable` | 全部网络输入像素 / 读取器判定有效的像素。legacy 只排除非有限值，不知道物理坏点 |
| `raw_saturated_fraction` | 完整实拍原文件中达到相机白电平的像素比例 |
| `ge_one_fraction` / `negative_fraction` | 处理后 ROI 中达到或超过 1 / 小于 0 的比例。PNG 会截断显示，网络保留这些值 |
| `edge_minus_center` | ROI 四侧各 10% 边缘均值减中心宽高各 40% 区域均值。受场景本身影响 |
| `usable_p95_ratio_to_sim` | 实拍有效像素 P95 的帧间中位数除以仿真对应量 |

若原始饱和率低而标定后的 `ge_one_fraction` 明显偏高，检查 `real_detector.gain_source`、增益和经验平场。`provisional` 表示绝对比例尚未标定。`trial_dn_per_unit_unpaired` 等于当前比例乘以 P95 比，仅适合亮度、曝光和内容相近场景的试验，不会回写设置。暗场和近距离白纸无法独立确定绝对比例。正式标定请用亮度尺度已知、配准的仿真与实拍对，并用独立场景复核。

### 2. 旧权重先做全图约束对照

在 `settings.py` 指定下列选项。先用 `False`，再改成 `True`，分别运行 `reconstruct_real.py` 和 `evaluate.py`。实拍输出按时间保存。独立仿真评测会写入 `output/evaluation`，两次运行应给不同的 `output`。全图分支与原分块共用同一套模型参数，可直接读旧的 tiles 权重。旧权重没有学过全图尺度，建议先用小幅校正进行对照。

```python
inference_checkpoint=r'D:\runs\checkpoints\epoch_060.pt',
inference_geometry='checkpoint',
inference_global_depth=True,
global_max_side=672,
global_blend=.25,
global_grid_hw=[1, 1],
report_tile_consistency=True,
```

`inference_global_depth=None` 复现检查点里的全图设置，旧检查点默认关闭。`True` 使用当前全图参数，`False` 关闭全图校正。该覆盖只用于独立测试和实拍。训练中的验证、预览与实拍始终使用训练配置。只支持 `spatial_mode='tiles'` 配合 `depth_backend='da'`、`'psf_lite'`、`'psf_corr'` 或 `'psf_dpt'`。

实拍结果中的 `tile_consistency.json` 和仿真 `metrics.json` 的 `per_image[].tile_consistency` 按左右、上下与整体比较相邻窗口。统计在余弦拼接前完成，`local` 和 `corrected` 分别是校正前和校正后。关闭时二者相同。单位均为米。

- `overlap_mae_m` 对相邻窗口预测的同位置深度差取绝对值，再对所有重叠像素对取平均。
- `mean_abs_pair_bias_m` 先在每对窗口内求带符号的平均差，再取绝对值，最后对窗口对等权平均。无重叠时两项都为 `null`。

两项都下降只说明块间更一致。还应核对留出场景的 MAE、3% 准确率、深度边缘，以及实测已知距离的平面。若各块一致但距离整体偏移，先降低 `global_blend` 并检查实拍强度。

### 3. 训练时联合监督全图与原分辨率窗口

默认 `use_global_depth=False` 保留原训练。使用已训练的 tiles 模型微调时，在 `settings.py` 设置下列参数并运行 `train.py`。将 `da_weights` 留空可只读取完整检查点。从官方权重起训则保留官方路径，令 `checkpoint=None`。

```python
spatial_mode='tiles', depth_backend='da', training_input='raw',
checkpoint=r'D:\runs\checkpoints\epoch_060.pt',
da_weights=None, da_weight_priority=False,
use_global_depth=True, global_max_side=672,
global_loss_weight=.2, global_blend=.5, global_grid_hw=[2, 3],
inference_global_depth=None, report_tile_consistency=True,
```

全图指中心裁剪之后的整幅 ROI。原分辨率窗口保留原始像素间距。全图支路将 3672×5496 测量按比例面积下采样为 449×672，传感器坐标仍对应原图像素中心。两个尺度共用同一后端和坐标嵌入，可选的额外细化器只用于原分辨率窗口。训练每次参数更新都重新预测粗深度。推理每幅图只预测一次粗深度，按窗口采样，不生成额外的全尺寸参考深度张量。

对每个窗口，以 L 表示局部深度，G 表示从全图粗深度按该窗口的传感器坐标双线性采样的参考值。先将 G−L 区域平均到 `global_grid_hw`，再双线性放大得到缓变偏差 D。输出为

$$Z=(1-\alpha)L+\alpha\max(0,L+D).$$

这里的 α 为 `global_blend`。零下限避免过大的背景修正把近物候选值推到负数，不按真值范围截断预测。`[1,1]` 只修正每窗平均偏差，`[2,3]` 允许偏差随空间缓慢变化。设 α 为 0 可以单独验证全图监督。降采样可能削弱双螺旋编码线索，不宜直接用粗预测替代局部深度。

原有 L1、边缘和重叠损失在校正后计算。另加 `global_loss_weight × global_l1`，记录到 `tile_training.jsonl`。令 M 为有效监督掩膜、T 为米制真值、A 为面积降采样、P 为全图粗预测，粗深度损失为

$$L_{global}=\frac{\sum |P\,A(M)-A(MT)|}{\sum A(M)}.$$

无效真值先置零。全图分支输入只含测量与可选的传感器坐标，标签和掩膜仅参与训练监督。两个尺度的梯度都回传至同一套模型。参数量不变，训练会多一次粗图前向与反向。显存不足时可降低 `global_max_side` 或开启对应模型的激活重算。

## 旧版完整深度回填 · phase_arch='legacy'

保留默认 `spatial_mode='tiles'` 可继续用连续窗口。要让训练、仿真验证及实拍都使用交错采样，在 [settings.py](settings.py) 中设 `spatial_mode='phase'`。若从旧配置迁移，请同时检查以下选项。

```python
spatial_mode='phase', phase_arch='legacy',
training_input='raw',
expected_hw=None, center_crop_hw=None, resize_before_inference_crop=False,
phase_grid_xy=[8, 8], phase_mask_mode='fixed', phase_mask_seed=41,
batch_size=2, inference_batch_size=1,
checkpoint_da_activations='auto', phase_refine_rows=256,
inference_geometry='auto', save_sampling_preview=False,
```

| 任务 | 入口 | 路径和设置 |
|---|---|---|
| 整图训练 | `train.py` | `train_y` 和 `train_depth` 放同名、已配准的单帧测量和米制深度。每张大图更新一次 |
| 仿真测试 | `evaluate.py` | 设 `standalone_eval_split='test'`、`val_y`、`val_depth` 和 `inference_checkpoint`。训练每轮也会测试 |
| 实拍重建 | `reconstruct_real.py` | 设 `real_dir`、`real_camera_profile` 和 `inference_checkpoint`。训练时另设 `real_each_epoch=True` 可按轮重建 |

仿真线性浮点 TIFF 使用 `sim_camera_profile=''`。带相机 DN 标记的仿真 uint16 TIFF 使用对应标定 JSON。实拍原始 uint16 先用匹配的标定校正，再拆子图。全幅图的 `sim_origin_xy`、`real_origin_xy` 通常留空。保持以上三个缩放与裁剪选项时，图像无须预先缩放或补零。整幅输出的米制 TIFF 和 NPZ 中的深度数组与输入同高同宽。PNG 另含测量、色条及可用的真值。

**交错与回填。** `phase_grid_xy=[a,b]` 表示每个采样单元横向 a 个、纵向 b 个像素。图像拆成 a×b 张覆盖相同视场的子图，每张尺寸为 `ceil(H/b) × ceil(W/a)`。使用 3672×5496 和 [8,8] 时，64 张子图各为 459×687。ViT-S 在右下补到 462×700，输出后去掉补位。若原图边长不能被网格整除，采样单元的空槽用 [-1,-1] 标记，回填时丢弃。这两类补位均不计入监督。

| `phase_mask_mode` | 取样方式 |
|---|---|
| `fixed` | 沿用原有互补随机分组，按种子在各单元内排列像素，相同尺寸、种子和网格复用坐标 |
| `regular` | 严格等间隔。零基第 k 张子图取 `Y[k//a::b, k%a::a]`，不依赖随机种子 |
| `learned` | 在固定随机分组上学习互换。额外的训练内存随全图尺寸和交换级数增长，加载时保留已学的采样布局 |

所有采样方式都将每个原始像素分配一次。网络按每个子图像素的真实原图坐标计算位置输入。各子图共享权重，先按原坐标回填，再计算整图有效像素 L1 与原图横纵相邻梯度损失。`overlap_loss_weight`、`tile_hw`、`overlap_hw`、`train_batches_per_frame` 仅影响 tiles。预览和分深度统计继续使用整图。

**显存。** 64 张子图在 `batch_size=2` 时分 32 组前向。`checkpoint_da_activations='auto'` 与 YOLO 同名后端选项在 phase 训练中逐组重算激活，在 tiles 下关闭。显存紧张先降到 `batch_size=1`。开启 `use_refiner=True` 时，回填后对粗深度与原测量分条处理，每条上下各多读 3 行以覆盖三层卷积的感受野。默认不额外写首帧全部子图与坐标，如需检查可设 `save_sampling_preview=True`。建议使用 raw，避免每帧重复在磁盘保存相同的坐标表。

**旧版权重对照。** 用已有 tiles 权重切到 legacy phase 时，先用整幅未裁剪且未缩放的输入。此时位置归一化可与传感器全幅一致。带坐标先验的 tiles 权重会检查传感器尺寸和原点；已裁小的文件不能冒充整幅。全图输入仍改变了散斑的局部邻接关系，跨模式直接推理用于对照，准确度需用相同模式微调后复核。建议对比同一组场景的 3% 准确率、每 0.1 m 的 MAE 和 `detail.jump_gradient_mae_m`，并观察周期性条纹。用已有整模型开始微调时设 `checkpoint`、`da_weight_priority=False`，查看 `weight_load.json` 中的实际来源。涉及旧版 phase 与传感器坐标之间的迁移时，位置投影重新学习。

## 全视场连续裁块（默认）

在 [settings.py](settings.py) 中填写数据、相机标定与权重路径后直接运行 [train.py](train.py)。无需生成掩码缓存。默认保留成像时的像素间距，不缩小整图。训练抽取连续局部，测试和实拍遍历整个视场。

```python
spatial_mode='tiles',
training_input='raw',
expected_hw=None, center_crop_hw=None,
tile_hw=[588, 812], overlap_hw=[140, 140],
use_coordinate_prior=True, use_refiner=False,
batch_size=2, train_batches_per_frame=1,
tile_boundary_probability=0.25,
depth_l1_weight=1., depth_edge_weight=0.1, overlap_loss_weight=0.05,
inference_batch_size=1, inference_geometry='auto',
```

**每轮训练覆盖多少位置？** [采样器](tile_training.py) 在可选左上角范围内沿行、列各分三段，按帧、轮和批次轮换九个分区。外侧分区每个轴以 25% 的概率直接贴边。整帧读入一次，每轮每帧默认抽一对相邻窗口，共同前向、反传并更新一次。不同批次的计算图互相独立。增加 `train_batches_per_frame` 可以用同一次读图训练多批。例如设为 4、`batch_size=2` 时，通常每帧抽 8 块、更新 4 次。训练采用随机抽样，单轮不保证遍历每帧全部位置。

**监督范围。** `min_train_depth_percent` 在抽块前按整幅输入或指定的中心区域筛帧。空窗会重采样。有效点稀疏或图像小于窗口而找不到有效邻窗时，保留单块深度监督。若整个数据集都没有可用配对，请检查 `tile_training.jsonl` 的 `overlapping_pairs`、图像尺寸及有效深度掩码。

**训练损失。** 每批按有效像素计算米制深度 L1，按块内有效水平和垂直相邻点计算预测与真值的深度梯度差。配对损失在两块共有且都有效的传感器坐标上，对两次预测的米制深度绝对差求均值。两边均接收梯度，缺少交集时该项为零。默认总损失为 `depth_l1 + 0.1 × depth_edge + 0.05 × overlap_l1`。验证指标只在融合后的图像上计算一次，避免重复统计重叠像素。每轮的 `tile_training.jsonl` 记录各项按更新次数平均的训练损失、窗口数与配对数。

**坐标。** 位置投影从零初始化，首次加载官方 DA 时不改变图像特征。坐标依次加上文件在传感器上的原点、中心裁剪和滑窗位移，按全传感器高宽归一化到 [−1,1]。重叠处同一物理像素具有相同输入坐标。My_code_11 写出的 TIFF 可自动读取 `sensor_hw` 和 `origin_xy`。无记录时按整幅传感器处理。若文件已经是无元数据的原生裁剪，填 `sensor_hw=[3672,5496]`，再填 `sim_origin_xy` 或 `real_origin_xy`，采用从 1 开始的 [横坐标,纵坐标]。相互冲突或越界会指出出错文件和设置。NPZ 的 `sensor_origin_yx` 采用从 0 开始的 [行,列]。

**推理。** [滑窗融合](tile_inference.py) 对 3672×5496 默认生成 8 行 × 8 列的 64 个矩形，常规步长为 448×672。末窗贴住真实边界，最后行、列的重叠分别为 192、160 像素。按实际重叠做余弦渐变，逐轴归一化后用 float32 累加。外边界不衰减。NPZ 的 `geometry_json.tile_plan` 保存窗口起点和尺寸。小图按实际尺寸运行，DA 在窗口内部自动补齐至 14 的倍数，输出再裁回。140 像素是参考近距散斑尺寸的起点，建议与较小重叠量在相同留出场景上比较。

**显存与速度。** 若显存不足先试 `tile_hw=[448,672]`、`checkpoint_da_activations=True`。正的配对权重要求训练批量为偶数且至少 2。设 `overlap_loss_weight=0` 可独立抽块并使用 `batch_size=1`，推理仍可重叠。推理吞吐由 `inference_batch_size` 独立控制。使用 `profile_train_steps` 测量训练分段耗时和峰值显存。原图查重先比较文件长度和三个小片段，再用完整 SHA256 确认候选。

**旧权重和对照。** 继续微调旧权重时填 `checkpoint`，只使用整模型权重可将 `da_weights=None`。同时填两种权重时，若希望整模型优先，请设 `da_weight_priority=False`。从旧版 phase 迁移时保留匹配的 DA 参数，坐标系不同的坐标投影会跳过并重新学习。建议使用默认 `strict_weight_load=False` 并检查 `weight_load.json`。要恢复旧基线，设置 `spatial_mode='phase'`、`phase_grid_xy=[4,2]`、`center_crop_hw=[1036,2072]`、`use_coordinate_prior=False`。掩码、`prepare_dataset.py` 缓存与分组预览只用于 phase。

| 独立测试和实拍的 inference_geometry | 几何配置来源 |
|---|---|
| `auto` | fusion 回放权重中的采样和裁剪。选择旧版 phase 时采用当前裁剪及固定采样配置，学习型掩码保留权重中的布局。选择 tiles 并读取 tiles 权重时使用当前窗口。选择 tiles 却加载 phase 权重时，兼容旧程序，仍回放 phase。查看启动日志中的实际模式 |
| `checkpoint` | 使用存档的窗口、裁剪及采样配置 |
| `settings` | 显式使用当前几何配置。学习掩码不可更改布局。相对坐标投影与绝对坐标投影不可直接跨模式回放 |

相机校正和实拍原点使用当前采集设置。训练中每轮评估使用本次训练几何。独立推理日志中的 `[geometry]` 可核对实际生效的设置。直接调用 Python 时，原生窗口训练用 `net.forward_tiles`，整图推理用 `reconstruct(net, y, c, device, meta=meta)`，其中 `meta` 来自 `read_pair` 或 [实拍入口](reconstruct_real.py)。原先的 `net.forward_frame` 是 phase 分组接口。

## 整图预览、训练集复测和学习率

在 `settings.py` 修改以下选项。训练仍用原生分块反传，预览和复测额外运行整幅滑窗推理。预览使用更新后的权重，结束后恢复训练模式。

| 设置 | 作用 |
|---|---|
| `center_crop_hw=None` | 处理输入文件的完整视场。手动指定中心区域时，整图指该区域 |
| `train_save_every=200` | 每轮第 1 步以及第 200、400… 步，在 `train/epochNNN/` 保存当前帧的测量、预测深度、真值三联 PNG。设为 0 关闭。只导出图像和预览记录 |
| `train_eval_every=5` | 第 5、10、15… 轮结束时，固定本轮最终权重，重新推理合格训练帧。按轮保存 `metrics.json`、`depth_bins.csv`、`depth_bins.png`。设为 0 关闭 |
| `train_eval_max_frames=None` | 默认评估全部合格训练帧。设为 20 等正数可用种子固定抽取一组图跟踪趋势。JSON 标记 `fixed_subset` 及合格总数。600 张 3672×5496 全图每次完整复测需要 38,400 个窗口前向，进度显示剩余时间估算 |
| `test_save_npz=True` | 改为 `False` 后，测试导出保留三联 PNG、米制 float32 TIFF 和统计。需要通过 `evaluate_masks.py` 使用同名 NPZ 进行定量评估时保持开启。实拍导出独立，已存在的 NPZ 不会自动删除 |
| `test_export_every=1` | 控制测试图像导出频率。每轮仍计算全部保留测试帧的指标与曲线，末轮必导出图像 |

**已有检查点可直接补算。** 设置 `inference_checkpoint` 为训练保存的 PT，`standalone_eval_split='train'`，确认 `train_y`、`train_depth` 后运行 `evaluate.py`。程序读取原始训练图像，按训练预处理和筛选规则评估全部合格帧，无需重训，不受训练时抽样上限影响。结果在 `output/evaluation_train/`。设为 `'test'` 评估 `val_y`、`val_depth`，结果在 `output/evaluation/`。比较同一权重时保持传感器坐标、输入校正、裁剪、推理精度和覆盖率阈值一致。复用独立评估目录时，历史图像文件可能保留。

**真值颜色。** 旧预览将填零的无效 GT 和最近有效深度画成相同深蓝色。新预览中灰色表示不参与监督，蓝色仍表示有效近距离。当前 My_code_11 的 global basis 仿真用边界深度查询范围外正深度的 PSF，保存的米制 GT 仍可越界。训练按整帧覆盖率筛选，局部窗口只要求有监督点。训练预览在 clip 下显示裁边后的监督。无效位置不直接进入损失和指标，其光强经 PSF 扩散仍可能影响相邻有效像素。原图模式可查 `train/epochNNN/previews.jsonl` 的 `pixel_counts` 和 `window_supervised_fractions`。前者分别列出低于下限、高于上限、非有限或非正、深度合格但测量无效、最终参与监督的像素数。后者是此次反传各窗口有效比例。缓存缺少原始标签时无法还原排除原因。

**如何区分整图偏差和局部细节丢失。** 对照同轮训练与测试的 `metrics.json`。两者均按实际有效像素汇总，重叠区域每个像素仅计一次。优化时的 `tile_training.jsonl` 按更新次数平均，含配对一致性项，`window_supervised_fraction` 按抽中次数计算。终端迭代显示当前 loss，轮末的 mean_loss 是各更新 loss 的平均值。

| 诊断量 | 如何理解 |
|---|---|
| `bias_m` | 全部有效像素的平均预测减真值。正值表示平均偏远，负值表示平均偏近。不同场景可能互相抵消，应同时看 `per_image` |
| `detail.jump_fraction` | 在横、纵相邻且两端有效的像素对中，真值深度差绝对值至少 0.1 m 的比例。该定义用于诊断，未修改训练损失 |
| `detail.jump_gradient_mae_m` | 仅在上述突变像素对上计算预测梯度和真值梯度之差的绝对值均值。与 `other_gradient_mae_m` 对照 |
| `detail.jump_abs_gradient_ratio` | 在真值突变位置计算预测绝对梯度之和除以真值绝对梯度之和。偏低提示边界衰减或错位，接近 1 也需检查梯度误差。无突变时为 null |

建议先固定一小组训练场景做过拟合对照。用相同的权重、视场与种子，先单独把 `train_batches_per_frame` 从 1 调到 2，再单独测试 `use_refiner=True`，比较相同优化步数下的 MAE、3% 命中率和边界误差。默认 588×812 输入在 ViT-S 中形成 42×58 的 token 网格。DPT 解码后，细化分支可额外用原像素尺度测量和粗深度预测残差。真值大幅上采样、光学模糊或配准偏差都会影响可恢复细节。若整体偏差仍大，先核对单位、同名图配准、相机校正及权重来源。续训旧模型时注意 `da_weight_priority=True` 会让同时配置的官方 DA 权重覆盖检查点中的 DA 参数。

**Plateau 调度。** 默认 `lr_scheduler='none'` 沿用固定学习率。需要时改为 `'plateau'`，用 `val_y/val_depth` 的完整验证统计调节下一轮学习率。此时该集合参与了模型调参，最终测试请另留独立场景。

```python
lr_scheduler='plateau', plateau_metric='mae_m',
plateau_factor=.5, plateau_patience=5,
plateau_threshold=.001, plateau_min_ratio=.05,
```

`mae_m` 和 `loss` 越小越好，`delta1` 和 `accuracy_3pct` 越大越好。默认相对改善门槛为 0.1%，建立最佳值后连续第 6 次有效验证未达改善要求时，各组学习率减半，下限为各组初始值的 5%。空验证集不推进计数。每轮的监控值、调整前后学习率和跳过原因见 `learning_rates.jsonl`。用 `checkpoint` 启动新一轮微调时，优化器和调度计数重新开始。若训练误差仍高且缓慢下降，过早降学习率可能加重欠拟合。

## 连接 My_code_11 的仿真与实拍

在 [My_code_11 标定入口](https://github.com/Gang-Qu/My_code_11/blob/main/run_detector_calibration.py) 读入同曝光、同增益、同分辨率的 uint16 暗场和白纸图，生成 `camera_profile.json`。在 [settings.py](settings.py) 编辑路径，直接运行各脚本，无需命令行参数。

```python
train_y=r"D:\sim\train\measurement",
train_depth=r"D:\sim\train\measurement\depth_gt",
val_y=r"D:\sim\val\measurement",
val_depth=r"D:\sim\val\measurement\depth_gt",
real_dir=r"D:\camera\scenes",
real_camera_profile=r"D:\camera\calibration\camera_profile.json",
sim_camera_profile="",
real_origin_xy=None,
repair_hot_pixels=True,
expected_hw=None,
center_crop_hw=None,
depth_scale=1., depth_min=.6, depth_max=9.,
real_each_epoch=True,
```

1. 训练和验证默认使用线性浮点光学测量。选择上例的根目录时，文件夹下的 `camera_uint16` 和 `depth_gt` 不会混入测量。若使用模拟相机读数，将 `train_y` 和 `val_y` 分别改为各自的 `camera_uint16` 目录，并将 `sim_camera_profile` 设为生成它们的同一 JSON。真值路径保持不变。使用预处理缓存时标定文件内容变化会要求重新预处理。
2. 原始实拍目录只放待重建的场景测量。标定图单独存放。读入完整传感器图时 `real_origin_xy=None`。若原图已在传感器上裁剪，填写起点的一基 (x,y)，例如 `[1713,1319]`。标定应用在缩放与中心裁剪之前。输入 TIFF 不应预先除以 65535、裁掉黑电平或逐帧拉伸。
3. 新训练使用 `python train.py`。按选择的模型提供权重。训练集和验证集使用不同场景。运行 `python reconstruct_real.py` 前，将 `inference_checkpoint` 设为训练生成的 `checkpoints/epoch_XXX.pt`。留空时直接运行官方预训练模型，无法据此验证已学习双螺旋散斑特征。训练中启用 `real_each_epoch` 和独立实拍入口均使用相同处理函数。
4. 旧权重恢复其网络、裁剪、采样网格和深度配置。相机配置、原始图片起点和坏点开关从当前设置读取。权重日志统计实际加载参数量和总参数量，分来源给出不匹配原因。若迁移到不同深度范围，请用新范围重新训练或微调。

### 光强与坏点

**可选的暗场和平场逐像素校正**。在 [reconstruct_real.py](reconstruct_real.py) 顶部的 `REAL_FLAT` 中设置以下参数。独立实拍、`tiles_region_joint/run_tiles.py` 的实拍分支和 `compare_measurements.py` 共用此设置。保持 `False` 可沿用原有读取方式。

```python
real_flat_correction=True,
real_dark_tiff=r"D:\camera\dark.tiff",
real_flat_tiff=r"D:\camera\white_5cm.tiff",
real_flat_min_dn=16.,
real_dark_hot_dn=1000.,
```

暗场、平场使用同曝光、同增益、同分辨率的整幅单通道 uint16 原始 TIFF。实拍图按传感器坐标先转 float32 计算 `(实拍 − 暗场) / (平场 − 暗场)`，再裁剪和分块。已预裁的场景设置一基 `real_origin_xy=[x,y]`。开启时直接使用比值，跳过 JSON、手动黑电平和增益，不做逐图拉伸或 [0,1] 截断。仿真输入保持原样。标定图建议放在场景目录外。

扣暗场后分母低于 `real_flat_min_dn`、原始读数达白电平或暗场达到 `real_dark_hot_dn` 的像素标为无效。用 3×3 邻域有效值的中位数填补，邻域无有效值时填 0。设 `real_dark_hot_dn=None` 或 `repair_hot_pixels=False` 可关闭暗场热像素阈值。大范围无效时先检查平场照明，避免用填充值做深度判断。

该比值以所选白纸平场为参考。白纸照明不均匀会改变校正结果，尤其是较暗的四角。建议用同一权重和同一批场景分别测试关闭、3 cm 平场和 5 cm 平场。开启后 `compare_measurements.py` 的 `real_flat` 为校正输入，`real_legacy` 为原始量程对照。

**原有 JSON 模式**

实拍和模拟 DN 经过 [camera_input.py](camera_input.py) 转换成线性强度 (D−B)/(G F)。B 是剔除一个最大坏点之后的暗场中位数，G 是每单位光强的 DN 数，F 是同一探测器坐标的经验相对响应。单张近距离白纸图无法把照明与系统通光效率分开，默认 F 为 1。若 JSON 的 `gain_source` 为 `provisional`，当前增益只是调试值，绝对亮度尚未标定。用同场景的独立实拍数据检查匹配程度。

模拟器输出的 `camera_uint16` 会核对原点及标定文件摘要。未经标定的旧图像沿用原始读取规则。无配置文件时可选用 `real_black_dn` 和 `real_dn_per_unit` 成对手动指定标量。标定模式保持 `input_encoding='linear', black_level=0., white_level=None, gain=1.`。亮度大于 1 的有效线性值会保留。

暗场最大值对应的像素位置固定。读实拍图时只在该传感器位置使用有效邻域中位数替代，不删除每一帧自身的最亮点。修复、非有限或达到保护阈值的位置在原始有效性掩膜中为假。实拍保存的 NPZ 含 `measurement_valid`、`measurement`、`depth_m`、`geometry_json`，深度 TIFF 保留 float32 米值。该掩膜反映输入是否可靠，不能解释为深度预测置信度。

### 设计审查与适用范围

当前 DA 或 YOLO 后端从编码测量学习米制深度。PSF 参与生成训练数据，重建本身没有测量残差反投影。连续窗口保留真实相邻像素，phase 将各子图的预测回填后计算监督损失。相机标定解决灰度与像素位置的对应问题，真实深度精度仍取决于标定、训练场景和真实光学响应的差异。

新训练默认保留整个视场和原始像素间距。此前将整幅 3672×5496 仅在训练时缩放为 1536×2500，会改变散斑形态和视场。原生模式要求测量与真值尺寸一致。已保存为米的深度 TIFF 保留 0.6–9 m 范围内的像素，模型的 Hypersim 输出头仍保持 20 m 标度。默认每幅图需要至少 80% 的裁剪区落入监督范围。场景深度跨度较大时可降低 `min_train_depth_percent`，始终跳过无有效监督的图像。

对于小散斑，4×2 子图的分解会拆开邻近测量像素。建议比较 `use_refiner=False/True` 两组训练，后者在全分辨率用原始测量和回填深度预测局部修正。也可在同一小块上测试 `phase_grid_xy=[1,1]` 作为保留邻接的对照。比较同一批独立场景的米制 MAE、3% 准确率及分距离误差。若要评价四角，请单独验证覆盖四角的区域，不能从中心裁剪成绩推断全场精度。

## 在 settings.py 切换模型

| 使用的模型 | `depth_backend` | 需设置的权重 |
|---|---|---|
| Depth Anything V2（默认） | `'da'` | 依下节设置 metric 或 relative 权重 |
| PSF-DPT | `'psf_dpt'` | 只支持连续窗口。首次训练用 `checkpoint=None`，独立推理填本模型的 `inference_checkpoint` |
| PSF-Corr | `'psf_corr'` | 只支持连续窗口。首次训练用 `checkpoint=None`，独立推理填本模型的 `inference_checkpoint` |
| PSF-Lite | `'psf_lite'` | 从头训练使用 `checkpoint=None`。独立推理必须填 `inference_checkpoint` |
| YOLO26n-Depth | `'yolo'` | `yolo_size='n'`，`yolo_n_weights='weights/yolo26n-depth.pt'` |
| YOLO26s-Depth | `'yolo'` | `yolo_size='s'`，`yolo_s_weights='weights/yolo26s-depth.pt'` |

首次使用 YOLO 时运行 `python -m pip install -r requirements-yolo.txt`。将已有的深度权重放在相应位置，也可在 `settings.py` 填绝对路径。训练运行 `python train.py`。独立测试和实拍分别运行 `python evaluate.py` 和 `python reconstruct_real.py`。DA 和 YOLO 在 `inference_checkpoint=None` 时可直接使用预训练模型。四个后端都支持将它设为训练得到的 `epoch_XXX.pt` 以恢复模型，采样和裁剪配置由 `inference_geometry` 决定。[YOLO 配置与整图验证](YOLO26_DEPTH.md)

## 选择 metric 或 relative 预训练权重

在 `settings.py` 的 `SETTINGS` 中按下表选一种。两条路径都使用同一份米制 GT，在回填后的深度图上计算损失、0.1 m 分箱和 3% 命中率。

| `da_model_type` | 预训练权重设置（以 `encoder='vits'` 为例） | DA 输出及米制转换 |
|---|---|---|
| `'metric'`（默认） | `da_weights='weights/depth_anything_v2_metric_hypersim_vits.pth'` | 官方室内头 `20 × sigmoid(logit)`，20 对应该权重的 `metric_max_depth` |
| `'relative'` | `relative_da_weights='weights/depth_anything_v2_vits.pth'` | 官方 ReLU 头输出相对逆深度，再用从训练集拟合的标定层转换为米 |

两类权重的一些参数名与形状完全相同，务必让权重来源、`encoder` 和模式相符。相对分支可加载编码器及 DPT 头。`metric_max_depth` 仅作用于 metric 分支。[DA V2 官方相对模型与权重](https://github.com/DepthAnything/Depth-Anything-V2#pre-trained-models) · [官方米制模型](https://github.com/DepthAnything/Depth-Anything-V2/tree/main/metric_depth)

相对模式使用所有子图共享的两个标量，将相对输出 `r` 映射为 `D = 1 / (softplus(softplus(g) × r + b) + 1e-6)` 米。这个初始化需要在自己的米制数据上标定。`freeze_da=True` 时仍可用 `lr_calibration` 训练这两个参数；`freeze_da=False` 时可与 DA 联合微调。测试与实拍从训练 checkpoint 恢复模型类型和标定参数。旧 checkpoint 自动使用 metric 路径。共享映射能否适应跨场景尺度变化，应在同一划分上比较两种初始化的测试分箱指标。[模型实现](model.py)

### 训练时设置 DA 权重优先级

将官方预训练文件放在训练机上，在 `settings.py` 填写上述模式对应的路径。从仓库根目录运行 `python train.py`。首次训练保留 `checkpoint=None`。若已训练过融合模块，要继续联合优化，可按下例载入第一阶段的整模型文件。

```python
# settings.py 的 SETTINGS 条目。把路径换成实际的第一阶段文件。
checkpoint='output/第一阶段运行目录/checkpoints/epoch_020.pt',
da_weight_priority=False,
freeze_da=False,
freeze_encoder=False,
```

两份文件中都存在且形状匹配的张量按下表决定优先级。

| 提供的文件 | `da_weight_priority` | 训练开始时的 DA 编码器和 DPT 深度头 | 其他已开启的模块 |
|---|---|---|---|
| 官方 DA 和整模型 checkpoint | `True`（默认） | 官方 DA 权重 | 从 checkpoint 恢复 |
| 官方 DA 和整模型 checkpoint | `False` | 第一阶段 checkpoint 中的 DA 权重 | 从 checkpoint 恢复 |
| 仅官方 DA（`checkpoint=None`） | 任意 | 官方 DA 权重 | 按模型设计初始化 |
| 仅整模型 checkpoint（当前模式对应的 DA 路径设为 `None`） | 任意 | 第一阶段 checkpoint 中的 DA 权重 | 从 checkpoint 恢复 |

### 只加载匹配的权重

训练默认使用 `strict_weight_load=False`。官方 DA 文件按 DA 模块内的参数名匹配，My_code_12 checkpoint 按整模型参数名匹配。**同名且形状一致的张量才会写入**。例如，若把单输出深度头改成三输出，仍可复用同形状的编码器和解码器参数。新末层的权重及偏置会保留当前初始化，可在微调时学习；请让需要学习的新层参与优化。

同时提供两份文件时，`da_weight_priority` 对每个匹配张量分别生效。高优先级文件缺少某层或形状不同，该层沿用低优先级文件已经加载的值；两份都缺少则保留模型初始化。若所有文件合计匹配 0 项，训练会提示核对权重路径和模型。设为 `strict_weight_load=True` 可要求每份文件与其目标模块完整匹配。

metric 和 relative 的输出含义不同。切换模式或更改 `metric_max_depth` 后，兼容模式仍会载入同名同形状的张量，需用当前米制真值重新验证。可学习掩码依赖特定的采样布局；已知规则版本、种子、网格或 tile 不一致时会跳过 `mask.*`，其余模块照常匹配。

训练启动日志显示每个文件匹配和跳过的项数。运行目录的 `weight_load.json` 分别列出已加载、缺失、多余、形状不同和不兼容的参数，并在 `da_tensor_sources` 中记录每个 DA 张量最终来自哪个文件或模型初始化。新一轮训练从第 1 轮开始，使用当前学习率新建优化器。

独立测试和实拍默认使用 `strict_inference_weights=True` 完整恢复所选 checkpoint。需要用架构有变化的代码运行旧 checkpoint 时，在 `settings.py` 设置 `strict_inference_weights=False`，程序按 checkpoint 配置构造模型，加载匹配张量，并在输出目录写入 `weight_load.json`。跳过的层使用初始化值，测试精度可能受到影响。[训练设置](settings.py) · [权重加载实现](model.py)

CPU 验证使用随机初始化的 metric ViT-S，将权重文件中输出卷积核的形状从 `[1,32,1,1]` 改为 `[3,32,1,1]`。训练入口加载了其余 238 个张量，报告中列出了跳过的卷积核，随后完成了前向和反向传播。该验证针对加载行为，未测量目标数据集精度。

## 按深度范围筛选训练与测试图像

在 `settings.py` 设置 `min_train_depth_percent=80.0`（百分数，取值 0–100）。训练和带真值的测试均只保留**裁剪后至少 80% 像素的真值深度在配置范围内**、且至少含一个有效监督点的整帧。覆盖率在 resize、中心裁剪之后、子图采样之前计算：

`覆盖率 = 100 × 裁剪区域内有限、为正且 depth_min ≤ GT ≤ depth_max 的像素数 / 裁剪区域总像素数`。

例如裁剪区有 500 个像素，400 个符合就保留，399 个就跳过。NaN、无穷、非正值和越界值都计入分母。通过整帧筛选后，默认只对测量有效且深度在量程内的点计算损失和指标。打开 `clip` 只增加训练监督。设为 0 可恢复原先“有监督点就保留”的行为。开启或关闭 `dataset_audit` 均执行相同的筛选。

原图模式可直接改设置后运行 `python train.py`。预处理也按当前阈值筛选；使用已有 NPZ 时可以提高阈值。若调低后有原来未缓存的图重新达标，重新运行 `python prepare_dataset.py` 或切换到原图模式。开启审查时，`depth_range_audit.json` 的 `splits.train.skipped_frames` 记录全部被排除的帧；关闭时在有排除项的运行目录查看 `skipped_train.json`。

每轮测试和独立运行 `python evaluate.py` 都在实际测试裁剪区域上判定覆盖率。只有保留帧的有效像素参与 MAE、RMSE、测试损失、0.1 m 分箱像素比例和相对误差 3% 以内的准确率。独立测试从当前 `settings.py` 读取覆盖率阈值，深度上下限由所选 checkpoint 决定，裁剪配置按 inference_geometry 选择。

每轮的 `metrics.json` 在 `evaluation` 中记录实际阈值（`min_depth_in_range_percent`）、候选帧数（`total_frames`）和保留帧数（`retained_frames`），在 `skipped_frames` 中列出被排除的标签路径。若测试集全部被筛除，有效像素数为 0，MAE 和准确率均为 `null`。实拍重建无需真值。

## 训练前审查数据集深度范围

填写数据路径后可单独运行 `python depth_audit.py`，在 `output/depth_range_audit.json` 查看结果。在 `settings.py` 设置 `dataset_audit=True`，训练会在加载 DA 前审查 train 和 val 一次，将报告放在本次运行目录。默认 `False`，训练和预处理都跳过完整范围统计与报告生成。原图训练在第一轮读到每帧时按训练覆盖率阈值筛选，后续轮次跳过已排除的帧；存在跳过的训练帧时，路径记在 `skipped_train.json`。直接运行独立审查脚本始终执行完整审查。报告同时记录单位换算 `depth_scale`、有效闭区间、逐帧明细和各集合汇总。

- `original` 统计原始深度 TIFF 换算为米、尚未 resize 或过滤的数值。`crop` 统计实际裁剪区域、应用有效性过滤前的数值。两处均报告正有限深度最小值、最大值，以及非有限、非正、低于下界、范围内、高于上界五类像素数。
- 终端的 `Depth audit train` 是训练集统计。`below`、`above` 分别是裁剪区域内低于下限、高于上限的正有限深度像素数；零、负数和非有限值在 JSON 中单列。`supervised` 是实际参与损失的像素数，要求米制深度在闭区间内且对应测量有效。`kept_frames=3/4` 表示 4 帧中保留了 3 帧。
- 直接运行 `python train.py` 即会筛选。默认范围 0.6–9 m 时，一张图里的 0.6、2、9 m 可以参加损失，0.1、10 m 和 NaN 被屏蔽。整帧监督点为零就跳过，下一张有效图继续训练。如果整个训练集都未达到保留条件，训练会提示检查覆盖率阈值、深度单位及裁剪；此时根据报告核对 `depth_scale`、范围和裁剪区域。筛选只决定训练和评价用哪些数据，原始图像文件保持原样。
- `retained_frames` 和 `zero_supervision_frames` 分别记录保留帧数和无监督帧清单。预生成缓存时只为保留帧写 NPZ；从已有缓存训练也会筛选。旧缓存仅能核实有效点数，过滤前的深度范围可在原始 TIFF 上单独审查。测试审查的 `splits.val.skipped_frames` 同时包括覆盖率低于阈值的帧和无监督点的帧。
- 交互终端在同一行刷新，左侧显示当前批的 `loss`，右侧显示 epoch、更新计数和本轮百分比，轮末补充测试 MAE 和 3% 命中率。输出重定向到日志时每轮保留一条汇总。

## phase 模式的速度与采样对照

本节到“准备训练数据并运行”之前的分组示例均需 `spatial_mode='phase'`。tiles 的每批含义和设置见文首。

### 如何缩短训练时间

| 慢在哪一段 | 可直接尝试的设置和取舍 |
|---|---|
| 从启动到第一步很久 | 已确认数据单位和范围时使用默认 `dataset_audit=False`。这样省掉全量审查读图和统计；训练按 train_depth_policy 处理越界像素，并检查有效训练/测试图是否重复。 |
| 训练结束一轮后，等待下一轮很久 | 先试 `test_export_every=5`。每 5 轮及最后一轮保存测试整图 TIFF、PNG、压缩 NPZ 和配置的掩码预览。所有轮次仍做完整测试推理，保存分箱 CSV、JSON、折线图及模型 checkpoint。独立运行 `evaluate.py` 仍会导出整图。默认 1 保留每轮图像。 |
| GPU 有显存余量，DA 前向占主要时间 | 同一裁剪、权重和种子下，把训练 `batch_size` 从 2 试到 4，或将 `inference_batch_size` 从 1 试到 2。以 8 张子图为例，训练 DA 调用从 4 次变成 2 次，仍是每幅图更新一次参数。对比每帧耗时和峰值显存；显存紧张时保留原设置。CUDA 默认启用 AMP 和 SDPA。 |
| 每轮重复解码原图、resize 很慢 | 固定数据与裁剪时，可运行一次 `prepare_dataset.py` 并试 `training_input='prepared'`。固定模式可直接读取已分组数据；可学习模式仍会还原整图并在线采样。NPZ 还存坐标，网络盘读取较慢时应实测 raw 和 prepared 的用时。 |

针对旧版 1036×2072、横 4 纵 2 的在线固定采样，模型现在复用同尺寸的线性像素索引进行取点、回填。可学习掩码训练在关闭坐标先验且无需导出坐标时，省去一次整数坐标交换。用本机 CPU 双线程对固定采样的取点和回填做交替计时，预热后 10 次中位数由 30.18 ms 降至 2.55 ms，输出逐像素一致。该测量只含索引操作；尚无目标 GPU、真实训练数据的整轮耗时。比较整轮速度时，请同时记录训练迭代耗时和轮末评估/写盘耗时。

### batch_size=6 时，50 次训练更新用 16 分钟

针对 3672×5496 输入，另有 DA 和两种 Restormer 配置的同尺寸训练步实测、整帧显存估算，以及用米制深度准确率判断是否值得换模型的方法。[DA 与 Restormer 的训练对照](RESTORMER_TRAINING_COMPARISON.md)

同尺寸的 YOLO26-Depth 使用官方权重逐子图预测，按坐标回填 70 张相位子图。说明包含 nano 与 DA 的原型耗时对照及米制标定方式。[YOLO26-Depth 大图接入验证](YOLO26_DEPTH.md)

如果这 16 分钟只包含 50 次训练更新，平均就是 **19.2 秒/大图**。一次更新会处理一幅大图的全部子图、回填、计算整帧 loss，再反向传播一次。`batch_size=6` 是每次 DA 前向的子图数。例如 `phase_grid_xy=[10,7]` 的一幅图有 70 张子图，需要 **12 组前向**；旧设置 `[4,2]` 只有 8 张，则需要 2 组。先核实实际训练裁剪尺寸和网格，单凭原始文件尺寸与 batch 值无法判断哪一段占主要时间。

**先在 `settings.py` 保留当前训练配置，设 `profile_train_steps=10`、`train_prefetch=False`，运行 `train.py`。** 每完成一次被计时的更新，运行目录立即追加一行 `train_timing.jsonl`。看第 2–10 条的中位数；首步含坐标初始化、优化器状态分配和整图预览。记录包括实际 `hw`、子图数、子图尺寸、每张子图的空间 token 数、前向分组数，以及 CUDA 设备、AMP 状态和峰值已分配显存。计时会同步 GPU，定位后设回 0，再用正常运行的 50 步墙钟时间对照。记录的 `total_s` 只覆盖保留帧的训练步骤，轮末测试和保存 checkpoint 单独耗时。

| `seconds` 中的主要耗时 | 优先尝试 |
|---|---|
| `read_wait` | 设 `train_prefetch=True`。后台提前读取并处理下一帧，当前帧继续在 GPU 上训练。raw 和 prepared 模式都支持，保留原有打乱顺序、过滤和每帧一次更新。代价是额外一帧左右的主机内存。开启后此项表示主线程实际等待数据的时间。 |
| `forward`、`backward` | 核实日志的 `amp`，以及 `checkpoint_da_activations`。CUDA 训练可保持 `amp=True`、`attention_backend='sdpa'`。若启用了激活重算且显存充足，可关掉重算。固定裁剪和网格分别测 batch 3、6 的秒/大图与峰值显存；调大 batch 只改变分组。若前向和反向占了 19 秒中的大部分，预读和快速导出带来的整步改善都有限。 |
| `loss` 或非整除网格的回填开销 | 本版自动优化：整帧损失以稠密掩码归约替代逐边布尔索引；基础采样表为补位槽分配独立索引，复用相同尺寸的取点、回填映射。仍按原有效像素及相邻有效像素对计算 L1 和梯度损失。回填计入 `forward`，其梯度计入 `backward`。 |
| `progress_and_preview` | 对照普通步和预览步。默认每轮第 1 步和之后每 200 步保存整图；仅预览步慢时，可使用 `fast_reconstruction_export=True` 降低 PNG 压缩开销。 |

**全参数前向和反向主导时，能实质减少计算量的是训练分辨率。** 如果任务允许先在较低分辨率训练，可以在新实验中用 `training_input='raw'`、`expected_hw=[1500,2500]`、`center_crop_hw=None`、`resize_before_inference_crop=False`。对整幅 3000×5000 的输入，这会保留训练视野并将训练像素数降至四分之一；测试仍在原始全幅评估。以 `[10,7]` 网格为例，每张子图的空间 token 由 1116 降至 288，DA 调用组数仍为 12。降低分辨率可能损失细节，计算量的比例也不等于实际耗时比例。用相同的全分辨率测试集比较 MAE 和 3% 准确率，必要时再用原分辨率微调。若必须从头保持全分辨率，则先保留原设置，依据分段数据选择预读、混合精度和显存优化。

**分项验证。** 本机 CPU 双线程、合成 3000×5000 张量：在约 85% 像素有效时，整图 loss 及其自身反传从 0.395 降至 0.190 秒；在 `[10,7]` 补位布局上，对规则互补坐标的单独取点、回填及反传从 0.364 降至 0.081 秒。均为预热后三次中位数，已核对梯度。两项测量均未包含 DA 编码器和解码器，不能据此推算目标 GPU 上 19.2 秒整步的最终加速比。[训练循环与计时](train.py) · [整帧损失](metrics.py)

### 3000×5000 数据集怎样加快重建

**对已有 checkpoint，先打开分段计时和快速导出，保持 FP32，在同一批图上比较。** 在 `settings.py` 的 `SETTINGS` 中设置以下条目。每轮测试、独立 `evaluate.py` 和实拍 `reconstruct_real.py` 都支持这些运行参数。独立运行时可直接调整推理批大小和精度，图像裁剪及采样布局仍取自 checkpoint。

```python
profile_reconstruction=True,
fast_reconstruction_export=True,
inference_batch_size=1,       # 先取得基准，再逐项试 2、4
inference_precision='float32',
```

| 对比预热后多帧的耗时 | 对应操作 |
|---|---|
| `export` 占比高 | 快速导出将 NPZ 改为无压缩存储，PNG 使用较低压缩级别。米制 TIFF、NPZ 字段和全尺寸 PNG 面板都保留，可继续做 mask 评估。代价是磁盘空间和写入带宽；网络盘上应比较实际耗时。导出测试子图预览也计入这一项，只需整帧结果时可设 `save_sampling_preview=False`。 |
| `reconstruct` 占比高 | 该项包含传输、采样、DA、回填及已开启的 refiner。先将 `inference_batch_size` 从 1 调至 2，显存有余量再试 4。70 张子图的 DA 调用数依次为 70、35、18，总像素数相同。CUDA 上还可以单独试 `inference_precision='float16'` 或支持时试 `'bfloat16'`。低精度可能改变预测，应在相同测试帧上对照 FP32 的 MAE、总体及分箱 3% 准确率。训练用的 `amp` 与这个开关独立。[PyTorch 混合精度说明](https://docs.pytorch.org/docs/stable/amp.html) |
| 首帧明显更慢 | 首帧可能包含固定掩码生成、索引建立和后端预热。比较同尺寸后续多帧的中位数。学习掩码推理现在先在周期 tile 上组合交换顺序，再对全尺寸数据做一次重排，直接使用已有掩码权重。 |
| `read_crop` 或 `metrics` 占比高 | 先对照本地盘与当前数据路径。测试的 `metrics` 包含有效像素、误差与分箱统计，实拍无需真值统计。测试的逐帧时间也保存在 `metrics.json → per_image → timing_s`，实拍逐帧打印。汇总画图、加载权重等一次性开销独立于这些时间。 |

**确认实际重建尺寸。** 看计时行中的 `(H,W)` 或同帧 NPZ 的 `depth_m.shape`。3000×5000 原图若使用旧版中心裁剪，实际 DA 输入来自 1036×2072 的区域。若 checkpoint 确实重建整幅 3000×5000，横纵网格 `[4,2]` 将得到 8 张 1500×1250 子图，每张补齐后有 9720 个空间 token；`[10,6]` 则得到 60 张 500×500 子图，每张有 1296 个。较小子图能降低全局注意力的开销，但同时改变采样布局和上下文。新训练实验可以对比网格，已有 checkpoint 的测速应先固定训练时的网格和裁剪。

**本机实测。** 合成 3000×5000 整帧、随机 ViT-S、固定 `[10,6]` 网格、CPU 双线程、FP32、每次一张子图，预建坐标并预热 DA 后单帧重建为 14.84 秒。在另一轮对同一组合成数组连续各导出一次，完整测试帧的 TIFF + NPZ + 三面板 PNG 从常规模式的 **10.21 秒**降到快速模式的 **1.67 秒**，PNG 解码像素逐点一致。这组导出不含采样预览和指标计算。另对学习掩码 `[10,7]`、tile `[16,16]` 的全尺寸坐标重排单测，CPU 预热后三次中位数从 617 ms 降至 42 ms，坐标逐点一致。以上是本机分项结果，目标 GPU 的吞吐、显存和低精度准确率需用实际 checkpoint 测量。[重建入口](reconstruct_real.py) · [结果导出](outputs.py)

### 超量程深度可以显示为最远距离吗？

若希望训练时也把越界点加入损失，原图 tiles 与 phase 均可设 `train_depth_policy='clip'`。下面解释默认忽略时的显示与评分逻辑。

**可以把超过上限的真值在显示图上画成最远距离，同时从训练和测试误差中排除。** 对较早的 0.5–5 m 任务，建议保留原始 TIFF，先根据原始米制深度生成有效掩码，再单独处理显示值。如果提前把 8 m 改写为 5 m，代码会把它当成有效的 5 m 真值，给模型错误监督，也会改变最后一个 0.1 m 箱的像素占比。低于 0.5 m 表示过近，NaN 表示未知；显示时用单独的无效色可以保留这些区别。

**默认 `ignore` 和常规复测**在测量有效、深度有限且满足 `depth_min ≤ GT ≤ depth_max` 时令 `valid=True`。不满足条件的标签在训练数组中填 0，并保留 `valid=False`；测量图仍按完整裁剪区域输入 DA。米制 L1 只使用有效点，梯度损失只使用两端都有效的相邻点。测试 MAE、RMSE、0.1 m 分箱像素比例和 3% 准确率均按有效真值统计。真值恰好等于 5 m 仍有效，即使预测超过 5 m，也按实际预测计算误差。整帧的真值全部无效时跳过有监督训练和测试。[标签与掩码](data.py) · [损失与指标](metrics.py)

例如真值为 `[0.3, 2.0, 5.0, 8.0]` m，预测为 `[1.0, 2.0, 5.4, 4.9]` m。只对中间两点打分：2 m 处命中；5 m 处误差为 8%，未命中。代码算得 MAE 约 0.2 m，3% 准确率为 50%。固定同一有效掩码后，将无效标签的占位值由 0 改成 5，得到的损失、梯度和指标均相同。**因此只改占位值不会提高范围内的重建精度，也不会教会网络将远处背景预测为 5 m。**

**实拍输出**没有逐像素真值可用来识别真实超量程区域。模型会给出整幅裁剪图的深度预测，米制 TIFF 和 NPZ 保存实际预测值，PNG 把配置范围以外的预测映射到色标端点。因此预览图中“最远”的颜色可能对应上限或更大的预测值。对有效 GT 评分时仍使用原始预测，避免显示截断掩盖误差。[输出保存](outputs.py) · [测试入口](evaluate.py)

### 大图训练时，三张灰度子图能否一次输出三张深度图？

**可以。优先用现有的 `batch_size=3` 验证吞吐和显存。如果目标是让三张子图共用一份 Transformer 计算，把它们填入 RGB 通道也可做成实验模型，但需要训练三路深度输出。** 两种方式的计算量和对预训练精度的影响不同。

| 方式 | DA 看到的输入 → 深度输出 | 对 70 张子图的计算 | 对精度的预期 |
|---|---|---|---|
| 现有模型，三张沿 batch 维并行 | `[3,3,H,W] → [3,H,W]` | 24 次调用，仍编码 70 个样本 | 每张子图独立预测，直接兼容现有 metric、relative 和已训练的 checkpoint |
| 三张不同子图分别占用 R、G、B | `[1,3,H,W] → [1,3,H,W]`（需改输出头） | 24 组，每组共用一套空间 token 和 DPT 特征 | 可利用同一采样单元内的相关性，也可能把前景和背景深度混在一起，需用真值验证 |

**现有模型如何设置。** 在 `settings.py` 中把训练的 `batch_size` 改为 3。若测试也要三张并行，在训练配置中同时设 `inference_batch_size=3`。70 张会分成 23 组三张和最后一张，全部预测按原坐标回填，仍按一幅大图计算损失、更新一次权重。相对默认训练值 2，调用数从 35 降到 24；GPU 已饱和时吞吐改善可能很小。训练中各组的反向传播信息会保留至整图损失计算完毕，调大 batch 后应实测峰值显存。[分批前向与回填](model.py) · [训练循环](train.py)

**灰度扩展本身能省多少。** 当前 `expand` 给同一灰度图创建三通道视图，随后按各通道均值和标准差归一化，形成三通道输入。每张子图只经过一次编码器。若只想省掉三通道归一化和首层卷积，可以将归一化折入 DA 的 14×14 patch 投影。对于 RGB 卷积权重 `W`、偏置 `b`、通道均值 `μ` 和标准差 `σ`，单通道等效核为 `W灰 = Σc Wc/σc`，偏置为 `b灰 = b − Σc,u,v Wc,u,v × μc/σc`。相同权重下可保持前向等价，后续 Transformer 和 DPT 仍逐图计算。若把折叠结果改为独立可训练参数，优化器的更新轨迹会改变。这是可选优化思路，当前训练入口使用原始预训练参数形状。[灰度归一化](data.py) · [patch 投影](da_vendor/depth_anything_v2/dinov2_layers/patch_embed.py)

**三张占用 RGB 通道的精度风险。** 当前互补掩码让三张子图同一行列的值来自原图同一采样单元内的三个位置。平坦表面上三处深度可能接近，物体边缘或细杆处则可能明显不同。DA 预训练的 RGB 通道描述同一位置的颜色，第一层就混合三通道，现有 DPT 末层也只输出一个深度。只更换输入时每组三张仍只得到一张深度图。如果将它复制三份回填，三个不同位置会得到同一预测。若探索共享编码，可先在固定掩码、固定子图编号下，把原单输出头的末层权重分别复制给三个输出作初始化，再让每路预测按各自坐标回填、分别接受真值监督；尾组填充的两路排除在回填和损失之外。开启坐标先验时，相应投影也要能表示三组坐标。官方末层与三输出末层的形状不同，默认会跳过这层；若要复制初始化，可显式转换其权重。复制初始化只能作为微调起点。[当前 DPT 输出头](da_vendor/depth_anything_v2/dpt.py) · [DA V2 官方模型](https://github.com/DepthAnything/Depth-Anything-V2)

**尺寸与验证。** 本仓库的子图数由 `phase_grid_xy=[横,纵]` 决定。若实际送入采样的是完整 3000×5000，网格 `[10,6]` 得到 60 张 500×500，DA 会补齐到 504×504；`[10,7]` 得到 70 张 429×500。518 并非这里的固定切块尺寸。改变网格也会改变子图的空间上下文，因此比较三张并行和通道打包时应固定网格、种子及裁剪尺寸。[采样实现](sampling.py)

在本机 CPU FP32、随机初始化的 metric ViT-S 上，使用同一组 3 张 518×518 灰度输入，逐张推理与 batch=3 的输出最大绝对差为 **1.91×10⁻⁶ m**；等效灰度卷积与原 RGB 卷积的首层输出最大绝对差为 **4.77×10⁻⁶**。这两项验证衡量数值一致性。三通道打包方案的真实精度与目标 GPU 的训练速度尚无实测。做选择时，可在同一批通过覆盖率筛选的测试帧上，比较整图 MAE、总体及每 0.1 m 分箱的 3% 准确率，并检查深度边界附近的误差；速度记录预热后每幅大图完整训练步（含反向和更新）的耗时与峰值显存。

## 旧版 phase 模式下让掩码随深度损失学习

以下设置仅用于 `phase_arch='legacy'`，fusion 使用固定或规则互补分组。

**可以跳过 `prepare_dataset.py`。** 默认 `training_input='raw'` 直接读取同名测量图和深度 TIFF，按同一几何配置 resize、中心裁剪，再在本次前向中分配像素。固定掩码仍是默认基线。要训练掩码，在 `settings.py` 的 `SETTINGS` 中填写数据和 DA 权重路径，并设置下面几项，然后运行 `python train.py`。

```python
training_input='raw',
phase_grid_xy=[3, 2],       # 横向 3、纵向 2，每幅图得到 6 张子图
phase_mask_mode='learned',
phase_mask_seed=41,
mask_tile_hw=[16, 16],      # 高、宽，以采样单元计
lr_mask=1e-3,
```

### mask_tile_hw 的含义与可学习采样原理

**`phase_grid_xy` 决定拆成几张子图，`mask_tile_hw` 决定哪些位置共用同一套交换参数。** 前者按 [横向数, 纵向数] 填写，后者按 [高, 宽] 填写，单位是**采样单元**。默认配置 `phase_mask_mode='fixed'` 时只使用种子生成的基础分组；切换到 `'learned'` 后，`mask_tile_hw` 才生效。

例如 `phase_grid_xy=[3,2]` 把裁剪图按 **2 行 × 3 列像素**划成小单元，每个完整单元提供 6 个点，分别放进 6 张子图。设 `mask_tile_hw=[16,16]`，每对交换开关都有一张 **16 行 × 16 列**的参数表。单元 `(u,v)` 查表位置是 `(u % 16, v % 16)`，因此单元 `(2,3)` 和 `(18,19)` 使用相同的交换决定。换算到裁剪图，这套决定每 **32 行、48 列像素**重复。各单元原先的随机分配可能不同，所以相同的交换决定仍可能选中不同的局部像素。若用旧版网格 `[4,2]`，同样的 `[16,16]` 对应 **32 行、64 列像素**。

**训练实际学什么？** 每个完整单元的像素全都会用到。训练学的是每个像素送进哪一张 DA 子图。一个像素换到另一张子图，就会与相邻单元分给那张子图的像素一起进入 DA；同一物理点由此可以获得不同的测量上下文。所有场景共用学到的分配规则，推理时由坐标和权重决定取点。测量亮度、预测深度和测试真值都不参与选择掩码。[采样实现](sampling.py) · [DA 前向与回填](model.py)

以种子 41、网格 `[3,2]`、参数表 `[16,16]` 为例，左上角单元在代码中的实际初始化如下。表内为裁剪图的零基 (行,列)。

| 子图编号 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| 基础固定分配 | (0,0) | (0,1) | (0,2) | (1,0) | (1,2) | (1,1) |
| 启用随机初始化的交换参数后 | (0,2) | (1,0) | (1,1) | (1,2) | (0,0) | (0,1) |

两行各自都恰好包含这 6 个坐标。代码用 5 层成对交换实现分配，每层分别有 3、2、2、2、3 对可交换的位置。每对开关的实数参数在 [−0.01, 0.01] 内随机初始化，大于 0 就交换，否则保留。因而这个例子共有 `(3+2+2+2+3) × 16 × 16 = 3072` 个可学习标量，参数在训练开始时初始化一次。

**调整参数表的效果。** 保持 6 张子图，改成 `[8,8]` 后有 768 个标量，更多空间位置共享决定；增大参数表则允许更多位置学习不同分组。`[1,1]` 是一个特殊情况：每个单元执行相同的置换，效果等于给完整子图统一换编号。由于各子图共用同一个 DA，且回填时恢复坐标，确定性推理下这种统一换号在数学上给出相同的整图深度。真正改变 DA 输入邻域的是**不同单元采取不同交换**。哪种表大小有利于 3% 命中率，需要用相同数据和训练预算比较。

**梯度与验证。** 训练使用直通估计器，用 sigmoid 的导数近似二元选择的梯度；测量分组和深度逆回填两处都参与反传。GT 和有效性掩码留在中心裁剪的原坐标系，位置先验使用本次实际选中的整数坐标。可设置 `freeze_da=True` 并关闭坐标先验、整合器，单独检验学习采样的贡献（N>1）。这仍是对已完整读入的测量做软件分组。要判断收益，用相同数据、DA 初始化及更新预算比较 `fixed` 与 `learned` 的测试 MAE 和 3% 命中率。

**测试和实拍。** 将 `settings.py` 中的 `inference_checkpoint` 指向本轮保存的权重，带真值测试运行 `python evaluate.py`，实拍运行 `python reconstruct_real.py`。checkpoint 包含掩码参数、网格、种子、规则版本和当前深度模型权重。推理从中恢复确定的整数坐标，对裁剪大图采样，逐子图预测米制深度，再按相同坐标回填。`save_sampling_preview=True` 会在导出整图的轮次中首幅测试图的 `sampling_N_parts/` 下保存编号子图、整组预览和实际使用的 `coords_yx.npy`，可与重载 checkpoint 后生成的坐标逐点核对。[采样实现](sampling.py) · [训练入口](train.py) · [权重回放测试](test_learned_mask.py)

## 准备训练数据并运行

在 `settings.py` 的 `SETTINGS` 中选择要读入的文件扩展名。配置可以是一个字符串或多个后缀组成的列表，支持大小写和省略前导点。例如，训练只用 PNG 时设 `train_image_extensions=['.png']`；同时使用 TIFF 和 PNG 时设为 `['.tif', '.tiff', '.png']`。每个匹配的测量文件各算一张样本，同名的 PNG 和 TIFF 若都被选中会分别参与训练。

| 配置项 | 作用 | 默认 |
|---|---|---|
| `train_image_extensions` | 训练测量图、训练审查和预处理 | `.tif`、`.tiff` |
| `val_image_extensions` | 每轮测试、独立测试及测试集审查的测量图 | TIFF、PNG、JPEG、BMP |
| `real_image_extensions` | 每轮和独立实拍重建的测量图 | TIFF、PNG、JPEG、BMP |
| `depth_extensions` | 训练与测试的单通道深度标签 | `.tif`、`.tiff` |

每张测量图按文件名主干配对唯一的深度标签。例如，同目录有 `scene.tif` 和 `scene.png` 两种标签时，可通过 `depth_extensions` 选用实际存储深度值的格式。`depth_scale` 仍按标签的实际单位设置。原图模式改完配置即可运行。缓存模式按清单中的来源筛选；如果要纳入之前没有缓存的文件，请用新设置运行 `prepare_dataset.py`，或使用 `training_input='raw'`。独立测试和实拍使用当前 `settings.py` 选择输入文件。

1. 安装适配设备的 PyTorch 和仓库依赖。在 `settings.py` 填写 `train_y`、`train_depth`、`val_y`、`val_depth`。同一场景的测量图与单通道深度 TIFF 使用同一文件名主干，二者须已配准。深度单位是米时用 `depth_scale=1`，毫米时用 `0.001`。
2. 默认直接读原图。仅在 legacy phase 模式下，若希望复用磁盘缓存，可先运行 `python prepare_dataset.py`，再设 `training_input='prepared'`。缓存保存固定基础分组及坐标。使用可学习掩码时，训练从缓存还原裁剪测量，再应用当前掩码。两条入口沿用相同的灰度转换、米制单位和有效像素规则。
3. 按所选 DA 类型填写对应的预训练权重路径，从仓库根目录运行 `python train.py`。训练入口默认逐项载入名称及形状均匹配的权重。tiles 每批独立更新。以下是 phase 的行为，每步使用同一幅图的全部子图，`batch_size` 控制单次 DA 前向的子图数，整帧回填后计算米制 L1 和可选的邻接梯度损失。显存紧张时可设 `batch_size=1`、`checkpoint_da_activations=True`，后者在反传时重算前向。模型选择及权重哈希见[官方权重来源](da_vendor/PROVENANCE.md)。
4. 每轮直接从 `val_y`、`val_depth` 读取测试大图，按配置选择全场或中心区域，连续窗口加权融合，phase 子图按坐标回填。实拍时在 `settings.py` 填训练产生的 `inference_checkpoint` 和 `real_dir`，运行 `python reconstruct_real.py` 即可。独立测试入口是 `python evaluate.py`，共用同一 `inference_checkpoint`。实拍和测试按 inference_geometry 确定采样配置，默认逐张子图前向。每轮实拍可设 `real_each_epoch=True`。

### 8 位或 32 位输入配 16 位深度真值

**可以直接训练。** 将 8 位或 32 位输入 TIFF 放在 `train_y`，将同名、已配准的单通道 16 位深度 TIFF 放在 `train_depth`。加载器把真值转换为 `float32`，再乘 `depth_scale` 得到米。网络输出米制浮点深度，在回填后的有效像素上计算 L1 和配置的相邻像素梯度损失。训练时保留浮点输出即可。[数据读取](data.py) · [损失计算](metrics.py)

- **真值单位。** 若 16 位真值以毫米存储，在 `settings.py` 中设 `depth_scale=0.001`。例如存储值 2000 对应 2.000 m，预测 2.040 m 时该像素的绝对误差为 0.040 m。若文件按其他比例编码，填写实际的“米/存储单位”。带非零偏移的编码需先解码，目前标签读取只执行乘法。
- **输入尺度。** 在默认 `black_level=0`、`white_level=None`、`gain=1`、线性编码下，`uint8` 输入除以 255，`float32` 输入除以 1，两者分别存储为 0–255 和 0–1 时可混用。如果 32 位输入保存的是实际米值、毫米值或 0–255 浮点值，应按它的编码换算到和其他输入一致的尺度。若 32 位是整数，默认白电平取该整数类型的最大值。显式配置的 `white_level` 会作用于所有输入；`depth_scale` 只作用于真值。[输入设置](settings.py)
- **验证范围。** 已在 CPU 用同一幅合成测量图的 `uint8` 和等值 `float32` 两种存储方式，配同一张 `uint16` 毫米真值，分别完成 ViT-S 前向、loss 计算和反向传播，两次 loss 相同。这验证了读取和监督流程。实际精度仍取决于输入保留的深度细节和配准质量。

## phase 模式可选预生成固定基础分组并检查子图

在 `settings.py` 中，`expected_hw` 和 `center_crop_hw` 均按 **[高, 宽]** 填写，`phase_grid_xy=[a,b]` 按 **[横向数, 纵向数]** 填写。例如：

```python
expected_hw = [1536, 2500]
center_crop_hw = [1036, 2072]
phase_grid_xy = [4, 2]
```

训练先 resize，再取中心 1036×2072，起点为零基 [250,214]。在每个 **b 行 × a 列**的单元内做固定随机分配，得到 a×b 张互补交织子图。以上设置产生 8 张 518×518 子图；改成 [3,2] 后，同一裁剪产生 6 张 518×691 子图。每个真实像素恰好出现一次；边缘空槽坐标为 [-1,-1]。旧版 [4,2] 布局保留以前的固定表，其他布局按种子、横纵数和单元行确定 PCG64 排列。修改布局、种子或裁剪尺寸后，重新运行 `python prepare_dataset.py`。[采样实现](sampling.py)

每张大图生成一个 NPZ 和一个同名预览目录。`crop.png` 显示裁剪后的测量与真值深度；`index.png` 汇总该帧全部子图；`part_001.png` 等文件单独保存每张带帧号及序号的子图，左侧测量、右侧深度。编号从 1 开始，第 k 张 PNG 对应 NPZ 第 k−1 项。预览标注只写到 PNG。清单记录预览路径、原始尺寸、缩放尺寸、裁剪起点及裁剪尺寸。

| NPZ 字段 | 形状 | 含义 |
|---|---|---|
| `y`、`depth`、`valid` | [a×b, ceil(H/b), ceil(W/a)] | 同一点的测量、米制深度和有效性，H、W 为裁剪后的高宽 |
| `coords_yx` | [a×b, ceil(H/b), ceil(W/a), 2] | 裁剪网格的零基 [行,列]。有效坐标加上清单的 `crop_origin_yx` 即得缩放网格坐标 |

### 实拍重建的中心裁剪

默认 `center_crop_hw=None` 重建输入全幅。指定中心区域时，先标定，再裁剪，再运行连续窗口或交错采样。训练期间每轮实拍使用本次训练配置，单独运行 `reconstruct_real.py` 时由 `inference_geometry` 决定裁剪来源。例如 3000×5000 的原图取 1036×2072 时，零基起点是 `[982,1464]`。[实拍入口](reconstruct_real.py)

**核对自己的结果**：打开实拍输出的同帧 NPZ，读取 `geometry_json` 中的 `source_hw`、`resized_hw`、`crop_origin_yx` 和 `hw`，分别对应原始尺寸、裁剪前尺寸、裁剪左上角和最终尺寸。`depth_m.shape` 与米制 TIFF 的高宽都等于 `hw`。PNG 含测量图、深度图和色条，画布更宽。已用合成 57×91 TIFF 验证：裁剪 51×73 时，直接裁剪的起点为 `[3,9]`，先缩放到 56×84 再裁剪的起点为 `[2,5]`；两种模式保存的测量像素均与预期裁剪逐点一致。[保存实现](outputs.py)


### 已生成的六子图示例

下面是一对合成测量与深度标签，通过正式预处理入口从 93×131 缩放至 100×160，中心取 81×121，按 [3,2] 生成 6 张 41×41 子图。目录中包含原始测量、深度 TIFF、训练 NPZ、裁剪预览与全部带编号子图。[示例数据与清单](examples/synthetic_grid_3x2/prepared/manifest.json)

![同一示例帧的六张子图，每项左为测量、右为深度](examples/synthetic_grid_3x2/prepared/frames-7vkd0bqg/frame_000000/index.png)

### fixed 掩码 NPZ 的自动恢复

`fixed` 模式首次使用布局时，会从仓库的 `masks/` 读取对应表，并检查数组尺寸、整数类型以及每个单元内所有位置是否恰好出现一次。文件缺失、截断、缺少 `offsets` 或排列不完整时，会用当前种子重新随机生成互补掩码，先写临时 NPZ，再原子替换目标文件。下次启动直接读取已保存的表。相同配置恢复出的布局与原生成算法一致，可以继续使用原模型权重。[读取与恢复实现](sampling.py)

默认横 4 纵 2、种子 41 沿用 `masks/fixed_seed41_v1.npz`；其他横纵布局按网格、种子和单元行列数分别保存。训练、测试和实拍共用这套规则。自动恢复的对象是采样掩码；带测量和真值的训练样本 NPZ 仍由原始配对数据生成。

## 两个独立模型开关

在 tiles 模式中，坐标指向整个传感器。可选残差修正先在每个窗口内计算再融合。下表为 phase 的顺序。

| `use_coordinate_prior` | `use_refiner` | 运行路径 |
|---|---|---|
| False | False | 所选后端逐子图预测，按坐标回填即输出 |
| True | False | 所选后端引入采样点坐标，回填即输出 |
| False | True | 回填后，用整图测量与粗深度预测深度残差 |
| True | True | 同时使用坐标编码和整图残差修正 |

### 各后端如何编码位置

新训练默认 `use_coordinate_prior=True`。所有后端都会用采样坐标将预测回填到整图，打开这个开关后，深度预测器也能直接使用每个采样像素的位置。开关关闭时，DA 仍保留 DINOv2 的位置嵌入，YOLO 仍保留骨干网络自身的空间运算。[设置](settings.py) · [取点、预测与回填](model.py)

**旧版 phase 坐标系。** fusion 按完整传感器坐标计算，见文首。旧版设经过 resize 和中心裁剪后的大图为 `H×W`，左上角为 `(0,0)`。对每个子图像素，按它在这幅大图中的真实行列 `(y,x)` 计算两个通道 `u = 2y/max(H−1,1) − 1`、`v = 2x/max(W−1,1) − 1`，边缘补位的坐标输入置零。例如两张互补子图的左上像素位于同一采样单元，却可对应不同的原始采样点，因此它们的 `(u,v)` 可以不同。可学习掩码改变取点时，坐标随测量值按同一规则交换。这里的原点随裁剪窗口移动。[采样坐标](sampling.py) · [坐标归一化](model.py)

| 后端 | 网络本身的位置处理 | 打开坐标先验后的注入方式 |
|---|---|---|
| PSF-DPT | 卷积金字塔与 1/32 尺度位置卷积 | 对同格 4×4 坐标求均值，经无偏置 1×1 卷积加入 1/4 特征，默认 128 个可学习参数，学习率为 `lr_psf_dpt` |
| PSF-Corr | 使用连续窗口的传感器绝对坐标 | 对同格 4×4 坐标求均值，经无偏置 1×1 卷积加到融合特征，默认 64 个可学习参数，学习率为 `lr_psf_corr` |
| PSF-Lite | 将相邻 2×2 测量重排为 4 个通道 | 对同格归一化坐标做平均，经零初始化的无偏置 1×1 卷积投影，加入第一层灰度特征，默认 32 个可学习参数，学习率为 `lr_psf_lite` |
| DA（metric 和 relative） | DINOv2 为子图内每个 patch 加上可学习的绝对位置嵌入。网格尺寸变化时，对预训练的二维 patch 位置表做双三次插值。 | 用无偏置的 14×14 卷积、步长 14，将子图每个 patch 内 196 个采样点的双通道坐标投影为一个向量（ViT-S 为 384 维），加到对应的图像 patch token。随后拼入 CLS token，加上 DINOv2 的位置嵌入，再进入 Transformer。 |
| YOLO26n/s-Depth | 骨干的 C2PSA 注意力块对 value 特征做 3×3 逐通道卷积，并将结果加到注意力输出，提供局部空间信息。 | 将灰度值复制为三通道。无偏置的 1×1 卷积把每个采样点的 `(u,v)` 投影成三个偏移量，加到该像素的三个输入通道，再送入 YOLO。每个通道的输入为 `灰度 + w₁·u + w₂·v`，三个通道一共学习 6 个权重。 |

五种坐标投影都从零权重开始，因此首次加入时对同权重模型的输出贡献为零。DA 和 YOLO 的投影参数进入 AdamW 的 `lr_extra` 参数组，默认学习率为 `1e-5`。冻结 DA 或 YOLO 后，已开启的坐标投影仍可训练。[DA token 实现](da_vendor/depth_anything_v2/dinov2.py) · [YOLO 输入实现](yolo_depth.py) · [YOLO 原生注意力实现](https://github.com/ultralytics/ultralytics/blob/c4b667b3ea188a487fe02617bdbb6458d596e4ba/ultralytics/nn/modules/block.py#L1319-L1344) · [优化器参数组](train.py)

整合器是三层 3×3 卷积，末层零初始化，输出为粗深度加残差。可用 `freeze_da=True` 只训练已开启的附加模块；使用固定掩码且两个模块都关闭时须允许至少深度头训练。[模型实现](model.py)

## 按多张 mask 评估一幅重建深度图

在 `evaluate_masks.py` 顶部的 `CONFIG` 填好三个路径，直接运行该文件即可。[评估脚本](evaluate_masks.py)

```python
test_png = "output/你的运行目录/test/epoch001/0000_scene01.png"  # 选一帧测试拼图
mask_dir = "data/scene01/masks"
output = "output/mask_eval"
```

- **图像来源与尺寸。** 选择带有 Measurement、Depth (m)、GT (m) 三个面板的帧 PNG。脚本从中提取重建和真值的原始 RGB 示意图，避开标题、色条、间隔和底部留白。每张 mask 以最近邻缩放至面板的实际宽高。真值和重建保留测试图中的像素、颜色和长宽比。mask 应覆盖同一裁剪视野。
- **查看结果。** 输出按测试帧和 mask 分目录。在 `gt_masked.png`、`prediction_masked.png` 查看对应的彩色示意图，黑色为 mask 外区域。测试文件夹中只有 PNG 时，也能直接生成这两张图和 `mask.png`，位于 `output/帧名/png_only/mask文件名/`。
- **计算误差。** 测试 PNG 经过颜色量化，超出显示范围的深度也会饱和。脚本自动查找测试 PNG 旁边的同名 NPZ，从 `gt_m` 与 `depth_m` 读取米制深度，先核对它们与两个面板的高宽，再计算 MAE、RMSE 和相对误差 ≤3% 的准确度。此时图片和误差图在 `output/帧名/mask文件名/`，统计在 `output/帧名/metrics.json`。有效 GT 范围和误差图的显示上限仍在 `CONFIG` 中设置。仅有 PNG 时，`png_only/metrics.json` 记录尺寸和缺少米制数据的状态。
- **汇总。** 在 `metrics.json` 的 `per_mask` 查看每张 mask 的指标和命中数。`mean_over_masks` 对各非空 mask 的指标等权求均值；`union_unique_pixels` 对所有 mask 的并集计算一次，每个有效像素只计一次；`pooled_with_repeats` 按每张 mask 的有效像素数加权，重叠像素按出现次数计入。

## 标记分割区域的几何中心并比较平均深度

在 `mask_medians.py` 顶部填写路径，运行 `python mask_medians.py`。脚本读取已有测试结果，无需加载 DA 或 YOLO。下面的配置处理一轮测试中的所有导出帧。[分析脚本](mask_medians.py)

```python
# 修改 CONFIG 内的对应字段
test_input='output/本次运行/test/epoch001',
mask_root='data/masks',
gt_input='data/val/depth',                  # 原始、未裁剪的真值
measurement_input='data/val/measurement',  # 有同帧测试灰度时也可用 None
output='output/mask_medians',
```

将所有 mask 图像直接放在 `mask_root` 指向的目录，例如 `data/masks/2.png`、`data/masks/10.tif`、`data/masks/区域A.bmp`。脚本读取该目录第一层的所有受支持图像，每张图代表一个区域，非零像素为前景。纯数字文件名按数值排序，其余按文件名排序。单帧和整轮测试都使用这个目录中的整组 mask。若各帧有各自的 mask，可以把 `test_input` 指向单帧、`mask_root` 指向该帧的 mask 目录。真值目录按原图名匹配，例如 `0002_007.png` 对应 `007.tif`。

**对齐规则。** 脚本优先读取该轮 `metrics.json` 中的 `expected_hw`、`center_crop_hw`、`depth_scale` 和有效深度范围，缺失整份文件时使用当前 `settings.py`。每张原始 mask 和原始 GT depth 都先按最近邻缩放到 `expected_hw`，再从同一个中心窗口取出 `center_crop_hw`。例如，先缩放到 1536×2500，再中心裁剪到 1036×2072，两者从相同的零基坐标 `[行250, 列214]` 开始取值。实拍或测试若使用过“原尺寸直接裁剪”，即使面板宽高一样，两种裁剪的视野也可能不同。脚本按记录的测试裁剪原点将已有预测最近邻映射至目标网格，预测面板中超出原测试视野的部分显示为黑色。每个 mask 分别记录裁剪后的总像素数、预测覆盖数和实际比较数；区域平均深度按两幅图共同有效的像素取算术平均。若要比较整个 mask，需要导出覆盖该区域的重建。缺少测试几何记录时，用原灰度图和本轮配置恢复；也可在 `source_hw` 填写原灰度图的高、宽。

**深度来源。** 重建优先使用同帧 NPZ 中的 `depth_m`，其次使用同名 `*_depth_m.tiff`。米制 TIFF 的 `pred_tiff_scale=1.0`，若自有 16 位 TIFF 每单位代表 1 mm，则设为 `0.001`。只有测试拼图 PNG 时，脚本按仓库色标还原**近似**重建深度，图和 JSON 均会标注估计来源，`png_endpoint_pixels` 记录可能发生显示截断的像素数。PNG 中已饱和的深度无法还原。真值深度来自原始数值深度文件。

每帧输出位于 `output/mask_medians/测试文件名/`。

- `prediction_gt.png` 和 `gray_prediction_gt.png` 在各面板用十字标出同一几何中心。深度图的十字旁显示中心像素的深度，图下逐个切片列出重建与 GT 的中心深度、区域平均深度（米）和参与平均的像素数。
- `centers.json` 保存连续质心坐标 `centroid_yx` 和实际标记像素 `point_yx`，均为裁剪图中从 0 开始的 [行, 列]。质心取裁剪后 mask 全部前景像素的行列均值。标记取最近像素，遇到半像素向较大的坐标取整。如果中心落在掩膜孔洞、区域外或对应深度无效，该中心读数显示为 `N/A`，JSON 中为 `null`。区域均值仍由共同有效像素决定。
- `prediction` 和 `gt` 分别记录 `point_depth_m` 和 `mean_m`，`mean_delta_m` 为重建区域均值减去真值区域均值。裁剪后为空的切片没有中心或平均深度。

下图为合成数据示例。

![相同的切片几何中心、中心点深度和各切片平均深度](examples/mask_medians.png)

## 结果与验证范围

全图 phase 已用 CPU、随机初始化 DA ViT-S 和合成 TIFF 验证。在 3672×5496、[8,8] 下，fixed 和 regular 都覆盖 20,181,312 个位置各一次，恒等映射回填逐像素一致。fixed 模式使用微批 2、坐标投影和按 256 行分条的细化层完成整图损失、反向与一次参数更新，随后经模拟的 uint16 相机输入完成同尺寸浮点深度推理。另用不能整除的尺寸对照校正后实拍入口与仿真入口，并核对分条与一次性细化的梯度。尚未用实际相机数据或目标显卡测量精度、耗时和显存。可运行 `python -m unittest test_full_phase -v` 复现小图测试。

连续窗口路径已经在 CPU 上以随机初始化的 ViT-S 和合成数据测试。对 3672×5496 测量执行了 64 窗融合，输出为同尺寸有限 float32。用默认两张 588×812 窗口完成一次全参数更新，编码器、坐标投影、深度头均有有限非零梯度。另用小图完成训练、整幅验证、实拍入口与权重回放对照。运行 `python -m unittest discover` 可重复单元与小图集成测试。真实深度精度、边界一致性改善和目标 GPU 峰值显存需用独立场景实测。

连续窗口训练预览采用整图滑窗融合，phase 训练预览采用整图回填。测试与训练复测的折线图均按真值每 0.1 m 分箱，分别绘制 MAE、δ₁、相对误差不超过 3% 的准确率和有效像素占比。空箱的准确率及误差曲线断开。

每轮测试的 `test/epochNNN/depth_bins.csv` 与独立测试的 `output/evaluation/depth_bins.csv` 各深度箱一行，和同目录 `metrics.json` 的 `depth_bins`、`depth_bins.png` 共用整套测试图的汇总结果。默认 0.6–9.0 m 共 84 箱，左闭右开，最后一箱含上界。

| 字段 | 计算方式 |
|---|---|
| `valid_pixels`、`pixel_fraction` | 箱内有效真值像素数，以及该数除以全测试集有效像素总数 |
| `mae_m`、`rmse_m`、`abs_rel` | 箱内绝对误差均值、均方根误差（米）和绝对相对误差均值 |
| `delta1`、`delta2`、`delta3` | 预测为正且 `max(pred/gt, gt/pred) < 1.25**k` 的像素比例，k 分别取 1、2、3 |
| `within_3pct_pixels`、`accuracy_3pct` | 箱内满足 `abs(pred−gt)/gt ≤ 0.03` 的像素数，以及该数除以箱内有效像素数 |

CSV 和 JSON 中比例取 0–1，折线图显示百分数。空箱的命中数为 0，准确率在 CSV 留空、JSON 为 null。例如 1 m 处允许误差为 3 cm，2 m 处为 6 cm。

运行 `python -m unittest discover` 可检验掩码覆盖、坐标回填和反传、开关的初始化等价性，并用临时图像完成一轮 ViT-S 训练、中心裁剪测试和实拍回放。集成测试使用随机初始化的同构 DA 权重文件。当前工作区未提供此次更换的原始配对数据和官方权重，因此已用合成帧验证固定布局的在线与缓存输出一致、可学习参数能收到梯度并改变取点、重新加载权重后坐标与测试深度可复现。实际精度收益仍需用目标数据衡量。

相对分支在 CPU 上使用相同随机 ViT-S 权重及输入与官方相对模型实现比对，原始输出最大绝对差为 0。另已验证标定梯度、冻结 DA 时更新标定层及独立 checkpoint 回放；此次未使用实际预训练文件或用户数据评估精度。
