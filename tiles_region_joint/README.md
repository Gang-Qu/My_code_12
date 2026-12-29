# 单帧灰度引导的 Tiles 联合深度重建

目标是减小同一表面在不同窗口内的米制深度偏差，同时保留斜面、台阶和局部细节。输入为一张编码测量图。推理不需要 Phase 权重、清晰图、深度真值或 Global Basis。没有额外的图像后处理步骤。

将本目录放在完整的 `My_code_12` 根目录中。保留根目录的 DA、窗口、坐标和测量读取模块，以及 `phase_guided_tiles` 的输入和评价工具、`optical_stage2` 的文件配对函数。网格传播函数已放在本目录的 `network.py`，无需另行安装 Phase 联合模型。沿用原 PyTorch 环境，另需 OpenCV、NumPy、Pillow、tifffile 和 Matplotlib。直接编辑 [run_tiles.py](run_tiles.py) 顶部的 `SETTINGS`，在 IDE 运行此文件。

## 1　先做无物理损失的对照

| 设置 | 首次训练建议 |
|---|---|
| `mode`、`tiles_checkpoint` | `'train'`，指向原 My_code_12 训练的完整 Tiles DA 权重。只含 DINO 或官方 DA 的权重缺少原工程配置 |
| `joint_checkpoint`、`resume` | 首次留空、False。填入新版权重后优先加载新版，True 同时恢复优化器、学习率调度、缩放器和进度，`epochs` 是目标总轮次 |
| `train_y`、`train_depth` | 线性仿真测量 TIFF 与同名米制深度。`val_y`、`val_depth` 指向独立验证集 |
| `depth_min`、`depth_max`、`depth_scale` | 默认 0.6、9.0、1.0。选用与本批真值和光学标定一致的范围。检查有效深度覆盖 |
| `train_tiles` | `'frozen'` 固定整套 Tiles，只训练新增模块。`'decoder'` 解冻 DA 深度头及已有标定层，`'all'` 联合微调。改变训练组时使用 `resume=False` |
| `tile_hw`、`overlap_hw` | 留空读取权重，也可显式填高宽。两个方向都要有重叠。`layout='quad'` 优先抽同帧 2×2 窗口，显存不足可用 `'pair'` |
| `tile_micro_batch`、`train_batches_per_frame` | 默认 DA 每次前向 2 窗，整组共同计算损失和反传。每图每轮默认抽 1 组，跨轮变化。若图太小或有效区受限，可退回双窗或单窗 |
| `w_physics`、`real_every` | 默认均为 0，先看纯深度监督。设置 `real_every=5` 可每 5 轮测试一次 `real_dir` |
| `mode='sim' / 'real' / 'both'` | 指定新版 `joint_checkpoint`。推理可只用本次训练的 `best.pt`，保持训练的网格、几何、深度范围等设置一致 |

原传感器为 3672×5496 时，优先使用 TIFF 的 `sensor_hw` 和 `origin_xy`，缺失时填写传感器高宽与 `sim_origin_xy`、`real_origin_xy`。原点按一基 [x,y] 填写，整幅为 [1,1]。`center_crop_hw` 在原图上截取中央 ROI 并同步更新绝对坐标。保留 `expected_hw=None` 和 `resize_before_inference_crop=False`。实拍相机 DN 数据应使用经验证的 `real_camera_profile` 或正确的 `real_black_dn`、`real_dn_per_unit` 等设置，避免重复归一化。预览中的 P1–P99 拉伸仅用于显示。

## 2　为什么能约束窗口内部

1. 全图一次提取灰度均值、标准差、水平和垂直绝对差分、有效覆盖率与传感器坐标共 7 通道。默认每 8 像素一个单元，3672×5496 对应 459×687。轻量 CNN 输出 24 通道上下文、粗米制深度和两方向的深度边界概率。边界标签来自相邻有效单元的真值深度差，阈值 `edge_gap_m=0.10`。纹理和阴影不自动等于深度边界。
2. 各原分辨率窗口共用 DA。深度头的 32 通道特征与对齐的上下文、局部深度、全局粗深度及覆盖率拼成 59 通道。学习粗深度混合比例、残差、传播时保留本地估计的权重。沿水平和垂直多尺度传播校正量，跨越高概率深度边界时减弱传播。保留 DA 的原分辨率深度细节。
3. 相邻窗口重叠区给出平均深度差 `d_ij`。网络根据其绝对值、离散程度和有效比例估计非负权重 `w_ij`，联合求每窗的偏移 `b_i`，最小化 `Σ b_i² + Σ w_ij (b_i − b_j + d_ij)²`。固定公共漂移的正则项不能恢复整图共同的绝对误差，因此保留全局米制监督。训练时求解当前组，推理时联合求解所有窗口，再以归一化余弦权重融合。
4. 重叠像素损失只看相同坐标。区域损失另在两窗真值并集上按四邻接、相邻深度差不超过 `region_jump_m=0.15` 建立连通域。一个域需在重叠处有至少 `region_min_overlap_px=16` 个公共像素，且两侧非重叠区域各有至少 `region_min_side_px=64` 个像素。连接后剔除重叠区，比较两侧的平均预测误差。

`L_region = mean_R |mean_left(R)(Z_pred − Z_gt) − mean_right(R)(Z_pred − Z_gt)|`

例如一面斜墙在左右两侧分别为 2 m 和 3 m，两侧预测都增加 0.2 m，区域损失为 0，绝对误差由 L1 负责。若两侧分别偏高 0.3 m、偏低 0.2 m，区域损失为 0.5 m。连通域表达局部连续表面，缓坡或细小连接可能连通两个物体。观察 `region_pairs/edges` 和边界误差再调整阈值。推理不使用任何真值连通域。

默认总损失为 `L1 + 0.10 L_gradient + 0.10 L_overlap + 0.20 L_region + 0.20 L_scene + 0.05 L_boundary + w_physics L_gray`。梯度项比较预测与真值的有限差分。重叠项对图求解前后两个输出取平均。全局深度用有效单元 L1，方向边界用正类加权 BCE。不同项的单位不同，权重是实验起点。

## 3　可选的局部 Global Basis 灰度损失

**必须有生成测量时的清晰源图 X。** 只有测量 Y、深度真值和散斑模型时，保持 `w_physics=0` 即可训练。将 Y 当作 X 再卷积会引入二次模糊，也会使深度朝错误方向优化。

先在 `SETTINGS` 改以下项目，运行 `mode='physics_check'`。只需训练集图像对、清晰图和光学模型，无需 DA 或验证集。

```python
mode='physics_check',
train_y=r'D:\dataset\train\linear',
train_depth=r'D:\dataset\train\depth_gt',
basis_root=r'D:\My_code_11\psf_global_basis',
basis_checkpoint=r'D:\weights\basis\best.pt',
clean_dir=r'D:\dataset\train\clear',
clean_mode='source',
physics_block_hw=[1,1],
physics_roi_hw=[128,128],
physics_rois=2,
physics_every=4,
physics_check_frames=3,
physics_check_mae=0.001,
physics_probe_m=0.1,
```

* `basis_root` 需包含 `run_basis.py`、`sensor_radiometry.py` 和 `encoding_probe/joint_operator.py`。使用仿真时的同一权重、分块、坐标及连续深度设置。支持未加通量表、未相机量化的线性测量。选择原始 float32 TIFF，`scene_depth_step_m=0`，`sim_camera_profile=''`、`gain=1`、`black_level=0`、`white_level=None`。不能用 camera_uint16 或预览图。
* `clean_mode='source'` 按同名主文件名读取原始 RGB 或灰度，复用原仿真的辐射转换、缩放及中心裁剪。原图缩放信息缺失时填 `clean_resize_hw` 和对应强度设置。`'aligned'` 用与测量图在训练裁剪前逐像素对齐的单通道线性浮点 TIFF 或 NPY。缺少光学元数据时会警告，请重点核对闭环。
* 训练时以连续预测深度在绝对传感器坐标查询核。源像素 p 对目标像素 q 的贡献为 `X(p) h(p,Z_pred(p),q−p)`。对 p 求和得到仿真测量，只在有效中心区计算与实际仿真输入 Y 的平均绝对误差。核为 31×31 时，128×128 计分区需要 158×158 源区。偶数核按原点保留不对称边缘。不会把窗口外的邻域当作零。
* `physics_block_hw` 匹配原仿真的空间共享大小，`[1,1]` 逐源像素查询。`physics_tile_pixels` 只控制单次处理量。一个组共抽最多 2 个满足完整有效深度、足量清晰纹理的区域。`physics_texture_min` 控制平均绝对灰度差分的下限。冻结光学权重，利用投影雅可比转置回传到深度。每个有效区域还要用真值前向一次核查一致性，开启会增加时间。

## 4　如何判断物理损失能否使用

1. 查 `physics_check.json`。`gt_mae` 是代入深度真值的灰度误差，超过 `physics_check_mae` 默认停止。依次核对源图、线性化、拍摄坐标、真值单位、权重和分块。检查模式的 `pred_mae` 同样使用真值。每帧的 `probe_minus_mae`、`probe_plus_mae` 仅在首个有效区域测试真值整体减、加 0.1 m。若要在完全相同的区域比较三者，设置 `physics_rois=1`。
2. 即使闭环通过，若正负扰动的灰度误差与闭环误差接近，说明本区域对这一级深度变化不敏感。可多查远近不同场景和纹理区，保留直接深度监督。
3. 通过后改 `mode='train'`，对照 `w_physics=0` 与 `w_physics=0.1`，其余设置和初始权重相同。默认从更新 1 起每 4 次调用一次。训练中查看 `physics.jsonl` 的 `rois`、`pred_mae`、`gt_mae`、`clipped_fraction`。若无有效区域，本次跳过物理项。若最后一项接近 1，预测普遍超出标定范围，截到边界后几乎没有光学梯度，应先改善基础深度。`history.jsonl` 中的物理项均值含跳过步的零值。
4. 比较独立验证集上 E 的绝对误差、3% 准确率、远距离分段和接缝指标。灰度损失减小本身不能证明深度变准。即使所有窗口都共同偏远 1 m，重叠一致性仍可能很好。

## 5　输出和对照

| 图中列号 | 同一权重下的前向开关 |
|---|---|
| A | 当次模型的局部 DA。解冻后会随训练改变，不含旧版可选全局后处理 |
| B | 加全图灰度上下文与局部校正 |
| C | 在 B 上增加边界引导传播，关闭窗口图 |
| D | 均匀传播加窗口图，去掉传播中的边界阻断 |
| E | 边界引导传播加窗口图，作为最终结果 |

C 与 E 比较窗口图的作用，D 与 E 比较边界对传播的影响。五项共用同一组训练权重。检验区域或物理损失的训练收益需分别关闭相应权重重新训练。

### 训练与每轮测试的图像

在 `run_tiles.py` 顶部设置保存间隔。训练和仿真测试的原尺寸 PNG 从左至右为测量灰度、最终重建 E、深度真值。两幅深度使用相同的米制范围和 0.25 m 色标，灰色表示不参与监督的真值像素。每幅保留当前完整 ROI 分辨率。若需整个传感器视场，使用完整输入并设 `center_crop_hw=None`。

| 设置 | 输出位置（相对本次运行目录） | 行为 |
|---|---|---|
| `train_save_every=200` | `train/epoch001/epoch001_iter000001_原图名.png` | 每轮第 1 次更新后及每 200 次更新后，重建该训练帧全部窗口。每轮重新计数，0 关闭。只存 PNG 和 `previews.jsonl` 索引 |
| `save_every=1` | `test/epoch001/0000_原图名.png` | 每轮对全部仿真测试图输出原尺寸三联图。设为 N 时每 N 轮及末轮保存，仍逐轮计算指标 |
| 同上 | `epoch_001/sim/frames/原图名/` | 同步保留 A–E 对照 `comparison.png`、`error.png` 和可选的原尺寸米制 `E_depth_m.tiff`。测试导出共用同一次前向计算 |
| `real_every=0` | `epoch_001/real/frames/原图名/` | 设为 1 并指定 `real_dir` 后每轮重建全部实拍图，保存对照图及可选米制 TIFF |

训练预览临时进入评估模式，不计算光学损失或参数梯度，保存后恢复原训练状态。预览额外消耗一次整图推理和 PNG 写盘时间。`history.jsonl` 将 `preview_frames`、`preview_seconds` 与 `train_seconds` 分开记录。`preview_width` 只控制对照图，`save_depth_tiff` 控制米制 TIFF。

每轮验证并按 E 的米制 MAE 调节学习率，保存 `epoch_XXX.pt`、最优 `best.pt` 和 `history.jsonl`。`summary.csv`、`per_frame.csv`、仿真 `depth_bins.csv` 和 `tile_consistency.json` 分别给出汇总、逐图、分段及融合前后窗口一致性。实拍无真值时，接缝下降只能说明连续性改善。

在 My_code_12 根目录可运行 `python -m unittest discover -s tiles_region_joint -p "test_*.py"`。光学测试默认在同级 `My_code_11/psf_global_basis` 查找模块，自定义路径可设置环境变量 `GLOBAL_BASIS_ROOT`。合成测试覆盖梯度、裁剪、跨窗偏差、训练、重载和推理，不能替代实拍精度验证。
