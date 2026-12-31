# 方案 E · 为 Tiles DA 加入同帧全场参考块

[run_reference.py](run_reference.py) 是统一入口。保留 My_code_12 的目录结构，沿用[根目录依赖](../requirements.txt)和能运行原 Tiles 的 PyTorch 环境。可直接在 IDE 里改脚本顶部的 `SETTINGS` 后运行。所有新增文件都在本目录，原来的训练、评估和实拍脚本可以继续独立使用。

## 每步读多少块

训练先读一张完整测量及其真值，或按 `center_crop_hw` 取共同 ROI。读取整帧与把所有窗口同时送进网络是两件事。默认每张训练图每轮抽一组，`train_batches_per_frame` 增加组数时会重新取样。`tile_accum_steps` 决定累积几组梯度再更新一次参数。

| 模式 | 每组大窗 | 每组全场小块 | 每组直接预测的区域 |
|---|---:|---:|---|
| `tiles` | 默认 2，受 `batch_size` 控制 | 128 | 2 个大窗 |
| `joint` | `quad` 通常 4，`pair` 通常 2 | 128 | 相邻大窗，另有整帧低分辨率灰度概览监督 |
| `reference_only` | 0 | 128 | 全部 128 个小块 |
| `reference_da` | 0 | 128 | 预训练 DINOv2 编码、全场交互、原 DPT 解码全部 128 个小块 |

前两种模式默认 `tile_micro_batch=2`，即 DA 每次最多处理 2 个大窗，同组共享小块特征。边界、有效真值分布和实际 ROI 尺寸可能减少可用大窗数。`use_references=False` 可在这两种模式关闭参考。原 Tiles 的 `use_global_depth` 若开启还会处理缩小的全场图。在每轮首组查看 `[sampling]`，在 history.jsonl 中查看每轮大窗和小块的实际数量范围。整帧预测只在预览、验证和实拍时执行，训练损失不依赖整图拼接。

## 全场随机小块直接输入预训练 DA

在 [run_reference.py](run_reference.py) 顶部修改已有项即可。网络实现在 [reference_da.py](reference_da.py)。建议先用已有的仿真 Tiles DA 权重，再对比官方米制权重。

```python
mode='train',
pipeline='reference_da',
checkpoint=r'D:\reconstruction\tiles\best.pt',
weights_kind='auto',
resume=False,
train_tiles='decoder',
use_references=True,
compare_without_references=False,
reference_grid_hw=[8,16],
reference_patch_hw=[112,112],
da_patch_micro_batch=16,
da_context_levels=[2,3,4],
reference_inference_batch=64,
reference_overlap_hw=None,
```

### 一组小块怎样进入 DA

下面以 ViT-S 为例。M 为同一帧的采样块数，B 为一次并行处理的块数。默认 M=128、B=16。每组只进行一次反向传播，8 批共同建立全场特征。每批之间不会更新权重。

| 计算位置 | 张量尺寸 | 作用 |
|---|---|---|
| 原生小块 | M×112×112 | 在全场合法起点上分层随机抽样，记录每块真实传感器坐标，不进行图像缩放 |
| DA 输入 | B×3×112×112 | 灰度复制三通道，沿用原 DA 的均值和标准差。尺寸不整除 14 时仅补右侧及下侧 |
| DINOv2 | 每级 B×64×384 | 每个 14×14 区域形成一个 token。ViT-S 取第 3、6、9、12 层，保留各自的 CLS |
| 每级的全场参考 | M×384 | 每块按有效测量的面积加权池化，再加入归一化传感器中心坐标的位置嵌入 |
| 块间注意力 | 每级 B×64×384 | 每块的 64 个空间 token 都可查询同一帧所有 M 个参考。默认只更新第 2、3、4 级，第 1 级保留原局部特征 |
| 原 DPT 的四级投影 | B×48×32×32，B×96×16×16，B×192×8×8，B×384×4×4 | 按每个小块自己的 8×8 布局恢复空间顺序，经过预训练的 DPT 多尺度融合与输出头 |
| 预测与监督 | M×112×112 | 每个小块像素只与对应坐标真值比较，补边部分裁去。原始米制输出尺度、已有的相对深度转换和可选细化层均保留 |

直接把小块沿 batch 维输入原 DA 时，块与块之间没有注意力连接。把不相邻的小块拼成图又会让卷积跨越虚假边界。因此这里保留原来的块内编码，在四级特征送入 DPT 之前建立同帧的跨块联系。每一级查询的计算为

$$
T_i=\frac{\sum_j m_{ij}F_{ij}}{\sum_j m_{ij}}+p_i,\qquad
F'_{ij}=F_{ij}+g\odot W_o\,\mathrm{Attention}(Q(F_{ij}+p_i),K(T),V(T)).
$$

其中 i 是小块，j 是块内 token，F 是 DINOv2 特征，m 是该 token 内有效测量的比例，p 是小块中心位置嵌入。T 收集同帧各块的摘要。没有有效测量的块不参加键和值的计算。g 为可学习的逐通道门控，初始为零。新注意力不会改变初始 DA 在**同一批小块**上的预测。更换窗口尺寸后，预测可以与旧大窗不同。对 ViT-S 的默认设置，新增参数共 608,352 个。全场信息只在特征层交换，未将来自远处的潜在边界直接写入本块。

### 权重、训练和评估

- **初始化**。可直接加载原 Tiles、Joint、旧方案 E 或官方 DA V2 权重。Joint 和旧方案 E 只取其中的局部 DA 及其附属层，旧跨窗模块和旧参考 CNN 会跳过，加载量及原因写入 weight_load.json。纯 CNN 的 `reference_only` 权重不含 DA，不能作为新模式的初始化。使用官方 Hypersim ViT-S 米制权重时，设置 `encoder='vits'`、`da_model_type='metric'`、`metric_max_depth=20.`，实验监督范围仍可设为 0.6–9 m。相对深度裸权重需要先训练米制转换。
- **优化**。`train_tiles='decoder'` 冻结 DINOv2，训练 DPT、跨块注意力、位置嵌入及已有的米制转换层。`'frozen'` 只训练新模块，`'all'` 同时微调编码器。对应学习率由 `lr_decoder`、`lr_reference` 和 `lr_encoder` 控制。原 `reference_layers` 与大窗的 `batch_size`、`layout`、`tile_hw`、`overlap_hw` 在这里不控制小块处理。保持原米制 L1 与深度梯度损失，关闭大窗的配对、图校正和概览损失。可选物理项要求物理 ROI 与散斑边缘合起来能放进小块。
- **显存**。`da_patch_micro_batch` 限制一次 DINO 或 DPT 的并行块数。反向传播前仍要保留整组多尺度特征，分批不能等比例压缩总显存。可开 `checkpoint_tiles=True` 重算激活，或把网格改为 `[8,8]`。若需要更多近距离散斑上下文，建议对照 128 个 112×112 与 56 个 168×168 小块，两组总像素预算接近。14×14 只对应一个 DA 图像 token，无法充分利用 DPT 空间层次。
- **测试**。将 `checkpoint` 改为本模式的 best.pt，设 `mode='sim'`、`'real'` 或 `'both'`，`resume=False`。可用 `pipeline='auto'` 自动识别。先用固定分区中心的小块建立同一套全场特征，随后完整滑动覆盖给定 ROI。默认 3672×5496 输入对应 128 个参考块和 2904 个待解码小块，重叠 28 像素，融合后输出原尺寸米制深度。参考块集合不随推理分批改变。不开启全场交互时省去这 128 个参考块的编码。
- **对照**。先用 `compare_without_references=True` 评估同一权重开关交互后的结果。再从相同预训练权重出发，保持小块采样、总训练步数、可训练 DA 层和曝光处理相同，分别训练 `use_references=True` 与 `False`。关闭后仍然逐小块走 DINOv2 和 DPT。另用旧大窗结果作为基准。核对已知距离的实拍区域、重叠误差与仿真分距离 MAE。小块可能缺少完整物体和跨块遮挡信息，降低拼接误差不能保证恢复正确米制深度。

## 独立 CNN 小块模式

在 [run_reference.py](run_reference.py) 顶部修改以下设置，其他路径及保存设置沿用现有入口。

```python
mode='train',
pipeline='reference_only',
checkpoint='',                # 从头训练。迁移时填旧方案 E 的完整 .pt
resume=False,
use_references=True,
compare_without_references=False,
reference_grid_hw=[8,16],
reference_patch_hw=[112,112],
reference_overlap_hw=None,    # 推理默认各重叠 1/4，即 [28,28]
reference_inference_batch=64,
```

- **训练**。全场划分为 8×16 个合法起点区间，每个区间随机取一块。128 块同时进入同一个小块编码器。每块保留原始像元邻域、有效掩码及绝对坐标，编码后生成一组 128 个向量，利用注意力在块之间传递信息。用上下文向量调制每块深层特征，与本块 1/4、1/2 尺度特征和测量逐层融合，直接输出 `[128,112,112]` 米制深度，输出范围由 `depth_min`、`depth_max` 决定。没有拼接远隔块来制造人工邻接。ROI 较小时，按合法起点数量减少采样，避免重复输入同一位置。
- **监督与显存**。只与原位置的真值计算米制 L1 和梯度差，不跨随机块比较边缘。无有效真值的组不更新。大窗重叠与区域损失自动关闭，物理项默认为零，若开启须确保物理 ROI 连同 PSF 边缘能放进小块。编码和注意力使用 `lr_reference`，调制与解码使用 `lr_head`。显存不足时可将 `reference_grid_hw` 改为 `[8,8]` 或开启 `checkpoint_tiles`。原 `batch_size`、`layout`、`train_tiles`、`tile_micro_batch` 不控制独立模式的分块数量。
- **整图重建**。默认 128 块即使不重叠也只覆盖 3672×5496 的约 7.96%。预览和测试先用同一个编码器生成固定的 128 个参考向量，然后用 112×112 小块遍历全图。步长 84，末窗贴边，合计 44×66=2904 个待解码小块。默认每次解码 64 块，共享全场参考，重叠位置用归一化余弦权重融合，保留输入分辨率。不使用 DA、大窗、Phase 或 Joint。整图输出沿用原测试指标、实拍校正、PNG、米制 TIFF 和可选的 NPZ。
- **权重**。默认独立网络有 384,105 个参数。已有方案 E 的训练权重可迁移 `encoder.*`，其余模块需要训练。普通 DA、原 Tiles 和旧 Joint 权重没有该编码器，不能用于独立模型。评估时填独立模式训练得到的 best.pt 并设置 `mode='sim'`、`'real'` 或 `'both'`，支持 `pipeline='auto'`。测试恢复训练时的网格和块尺寸，可用 `reference_overlap_hw` 覆盖推理重叠。断点续训沿用下述规则。

独立模式检验小片区散斑与稀疏全场上下文能否支撑估深。与原双分支对照时，视野、模型容量和预训练条件也发生了变化。建议比较已知距离的实拍 ROI、仿真分距离误差和重叠区域一致性。接缝变少本身无法证明深度精度提高。

## 旧 Tiles 与 Joint 的最短使用流程

1. 首次训练设置 `mode='train'`、`pipeline='auto'`、`resume=False`。将 `checkpoint` 指向已有的连续窗口 Tiles DA 或 tiles_region_joint 的完整 .pt。填写 `train_y`、`train_depth`、`val_y` 和 `val_depth`。测量与米制真值同名同尺寸，训练与验证分开。
2. 建议先用少量样本运行 1 轮，确认窗口、量程、输出图及参数量。训练时默认微调 DA 解码器和参考模块。若要单独检验参考块，设 `train_tiles='frozen'`、`train_joint_head=False`，先锁住所有旧参数。旧权重刚加载时参考贡献为零，直接推理不会自动改善接缝。
3. 正式评估设 `mode='both'`、`resume=False`、`checkpoint` 指向新训练产生的 best.pt，填写 `real_dir` 和相机校正项。开启 `compare_without_references=True`，会用同一组已训练权重和同一幅测量再关闭参考模块跑一次。只跑仿真设 `sim`，只跑实拍设 `real`，无需提供训练目录。
4. 断点续训设 `mode='train'`、`resume=True`、`checkpoint` 指向本目录的 epochNNN.pt，`epochs` 是目标总轮数。恢复优化器、学习率调度、梯度缩放、随机数状态及历史最优 MAE。每次运行创建新目录，若后续没有更优结果，历史 best.pt 留在上次目录。更换冻结方式或重新指定学习率时设 `resume=False` 仅加载网络。

## 与 Tiles + Phase 的区别

| 对比项 | 以前的双模型校正 | 本目录的参考块方法 |
|---|---|---|
| 输入 | 连续窗口，加全场交错采样的子图 | 连续窗口，加来自同帧原像素间距的小片区 |
| 全场信息 | Phase 的稠密深度、边界或相对顺序 | 稀疏灰度纹理、光斑线索、有效性与传感器坐标 |
| 发生作用的位置 | 如 [tiles_calibrated_phase](../tiles_calibrated_phase)，先得到两张深度图，再以 Tiles 标定 Phase | 在 DINOv2 编码过程中用交叉注意力更新局部特征，继续走原 DPT 深度头 |
| 权重与计算 | 需要两套重建权重，可以免训练做结果融合 | 一套 DA 和一个轻量参考编码器，参考模块需要训练，不加载 Phase 权重 |
| 风险 | 两模型可能同时带有米制偏差，Phase 边界也可能源于纹理 | 稀疏参考会漏掉小物体，注意力可能只学到全局亮度或场景先验 |

原版 Joint 若由 `pipeline='auto'` 识别出来，仍保留灰度概览、边界预测和窗口图校正。纯 Tiles 若原来打开了 `use_global_depth`，也可保留共享 DA 的粗深度预测。这两个旧功能与新参考块相互独立。若要测最简单的单 DA 版本，选 `pipeline='tiles'`、`use_global_depth=False`、`tile_bias_strength=0.`。本方案的名称 E 与历史 A–E 对照中最后一张图的编号分开理解。

## 参考信息怎样进入 DA

- 以 3672×5496 全图、588×812 窗口、重叠 140×140、ViT-S 为例。默认得到 8×8 个推理窗。每窗以原分辨率进入旧网络，14×14 的 patch embedding 产生 42×58 个图像 token，局部特征为 `[B,2436,384]`。保留原位置编码和坐标先验。窗口不要求固定为 518。
- 参考网格 `reference_grid_hw=[8,16]` 划分的是合法裁剪起点。每格选取一块连续的 `reference_patch_hw=[112,112]`，同组所有窗口使用同一组参考。训练按种子、轮次、帧和组随机选点，推理用每格中央的起点。小于参考块的区域以有效掩码补齐。全场始终指本次载入的 ROI，裁掉的部分不会参与计算。
- 参考编码器的输入为 `[128,2,112,112]`，两通道分别是灰度测量和有效测量掩码。四层卷积输出 `[128,64,14,14]`，按掩码加权池化，投影至 384 维，再加参考块中心归一化传感器坐标的嵌入。每块得到一个向量。真值深度及其有效掩码不进入参考编码器。
- 默认在 DINOv2 第 6、9、12 层输出后，用本窗图像 token 作 Q，128 个参考向量产生 K、V。4 个头，每头 32 维。每层执行 `X' = X + g ⊙ Wout·Attention(Q,K,V)`，仅更新图像 token，保留 CLS 和寄存器，不改变原有 DPT 的二维排列。旧权重首次载入仅将门控 g 置零。第一步先学习门控，后续梯度进入参考编码器与注意力投影。
- 推理每帧只做一次参考编码和每层 K/V 投影，所有窗口共享。训练每个同帧窗口组重新计算，避免复用已经更新过的参数及计算图。默认 ViT-S 新增 695,136 个参数。参考输入为 float32 时约 12.25 MiB，训练显存还包含特征、梯度和优化器状态。无需再跑完整的 Phase DA，但相对纯 Tiles 增加了卷积和交叉注意力计算。
- 14×14 是 DA 的分词尺度。对超过 31 像素的散斑，单个 14×14 小块很容易截断关键结构。112 是实验初值，可比较 56、112、168。参考块只总结局部统计，若近距散斑更大仍可能被截断。不要把远隔的小块直接拼成图像交给卷积层，拼接的邻接关系与光学邻域不符。

## 权重与设置

| 输入权重 | 行为 |
|---|---|
| 原 Tiles DA 完整 .pt | 严格恢复模型、编码器规格和米制头。默认沿用权重中的窗口和粗深度设置 |
| tiles_region_joint 完整 .pt | 自动恢复 Joint。显式指定 `pipeline='tiles'` 可仅提取其中局部 DA，打印舍弃部分的参数量 |
| 官方 DA V2 .pth | 需手动给出 `encoder`、`da_model_type`、`metric_max_depth`。裸权重不会记录这三个条件。相对深度头需要训练米制转换，官方权重不等价于已适配散斑的 Tiles 权重 |
| 本目录保存的 .pt | 严格恢复参考层、采样网格、参考块大小、旧模型与分支参数，不再读取旧文件。仍按当前入口提供数据、实拍校正和训练设置 |

- `weight_load.json` 记录实际加载参数量、模型总参数量、新增量与跳过原因。旧 Phase、YOLO、PSF 网络不兼容。旧 Tiles 显式选 `pipeline='joint'` 时新增的 Joint 头也需要训练。结构不兼容会直接报错。
- `batch_size` 是普通 Tiles 同帧窗口数，配对监督要求偶数。Joint 由 `layout='quad'` 或 `'pair'` 决定相邻窗口关系。`tile_micro_batch` 和 `inference_batch_size` 控制每次 DA 的训练和推理窗口数。`tile_accum_steps` 可累积多个窗口组再更新一次，尾组按实际数量平均。
- 每帧读取完整测量和真值，默认预读下一帧。这里不能只读取局部 TIFF 行带来获取全场参考。显存不足优先降低 `tile_micro_batch`，然后试 `checkpoint_tiles=True`，CUDA 可选择 `precision='bfloat16'`。冻结 DA 参数仍需对插入点以后的运算反传，不能将冻结部分全部包在 no_grad 中。
- 基本监督为米制 L1、深度梯度差、同一传感器像素在重叠窗口中的深度差。原有区域平均残差项由 `w_region` 控制，Joint 保留概览和真实深度边界监督。启用原 Tiles 粗深度时保留面积加权粗深度损失。默认使用测试目录的整图验证 MAE 调节 Plateau，严格独立的最终测试集请另留目录，训练结束后单独用 sim 跑。
- `w_physics=0` 时不依赖 My_code_11。如需灰度物理损失，先设 `mode='physics_check'` 并指定与生成数据一致的 `basis_root`、`basis_checkpoint`、`clean_dir`。RGB 原图用 `clean_mode='source'`，`clean_resize_hw` 应与原仿真一致。确认真值回投能重现线性测量，再调正 `w_physics`，检查 physics.jsonl 中的有效区域数、真值回投误差、预测回投误差与越界比例。

## 实拍、筛选与输出

仿真推荐直接读线性 float32 TIFF。保留大于 1 的有效测量，不逐帧除最大值。灰度测量和深度真值要求对齐。训练、仿真与实拍共享 `center_crop_hw`，均保留像素间距。输入已裁剪且无元数据时，填 `sensor_hw=[3672,5496]` 和对应的 `sim_origin_xy` 或 `real_origin_xy`，采用一基 [x,y]。内部坐标为零基 [y,x]。

实拍 uint16 可用以下方式之一。比较时各模型必须使用相同的校正设置。

- 设 `real_flat_correction=True` 并填 `real_dark_tiff`、`real_flat_tiff`。按传感器坐标计算 (实拍−暗场)/(平场−暗场)，屏蔽无效分母与坏点。该设置优先于 profile。白纸照明不均匀时，这个比值本身也可能引入空间偏差。
- 填有效的 `real_camera_profile`，或同时设定已标定的 `real_black_dn` 与 `real_dn_per_unit`。仅为复现旧的无标签 uint16 按满幅缩放才使用 `allow_legacy_uint16=True`。
- 训练用 `train_depth_policy='ignore'` 或 `'clip'`。后者只对优化阶段的有限正值越界真值夹到端点。仿真主指标始终使用量程内有效像素，`report_test_endpoints` 单独统计越界点与端点的距离。当前默认 `min_train_depth_percent=0`，至少需一个原始量程内的有效像素。复现旧实验请保持原来的筛选阈值。

输出默认放在 `runs/reference_时间戳/`，每轮保存 epochNNN.pt，验证 MAE 改善时保存 best.pt。训练首步和每 `train_save_every` 步保存当前帧整幅 ROI 的 PNG。每轮仿真测试，`save_every` 控制图像保存间隔。`train_eval_every` 控制额外训练集整图评估，`real_every` 控制实拍重建，0 表示关闭。仿真和实拍结果主目录保存 PNG、米制 float32 TIFF，NPZ 分别用 `test_save_npz`、`real_save_npz` 控制。Joint 额外的 A–E 对照由 `joint_controls` 控制，`save_depth_tiff` 只控制该对照目录的 TIFF 副本。关闭 Joint 对照时使用只求最终图的路径，省略逐窗一致性统计。

## 怎样判断是否有用

1. 用完全相同的预处理、窗口位置和权重，比较打开和关闭参考后的 `reference_comparison.csv`。仿真 `mae_improvement_m` 为关闭时 MAE 减开启时 MAE。正值表示改善。检查 `depth_bins.csv` 中每 0.1 m 的有效像素量、MAE 和 3% 准确率，避免总体结果由近距样本主导。
2. 对照 `tile_consistency.json` 中 `overlap_mae_m` 和 `mean_abs_pair_bias_m`。前者按重叠像素计权，后者先算每对窗口的有符号均值，再取绝对值并对窗口对平均。数值减少表示同一位置的预测更一致。恒定深度也可能得到很小的窗口误差，需要同时看仿真精度与实拍已知距离。
3. 实拍 `per_frame.csv` 的 `p05_m/p50_m/p95_m` 和 `below_5m_fraction` 只描述预测分布。用独立测距的 2、3、5、8 m 平面或固定 ROI 检查实际偏差。若接缝减小但 2–3 m 物体仍落在 5 m 以外，先核对测量单位、平场和光学域差异。各窗共享同一种错误不能算标定成功。
4. 关闭参考的同权重对照只衡量推理依赖。要比较训练收益，应从同一旧权重开始，另训一组 `use_references=False`，保持数据顺序、训练步数与其他参数相同。若所有旧参数都冻结，直接评估旧模型作为基线。

在仓库根目录可运行 `python -m unittest discover -s tiles_global_reference -t .`。测试使用合成 TIFF 与随机初始化的真实 ViT-S 结构，检查兼容性、梯度、重算、断点续训及输出，不代表实验系统的深度精度。
