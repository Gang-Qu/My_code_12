# 使用 YOLO26-Depth 重建 3672×5496 的测量图

训练、测试和实拍支持 YOLO26n-Depth、YOLO26s-Depth 和原有 DA。安装 `requirements-yolo.txt` 后，在 `settings.py` 的 `SETTINGS` 中修改对应条目。[设置](settings.py) · [YOLO 子图预测实现](yolo_depth.py)

```python
depth_backend='yolo',
yolo_size='n',                              # small 改为 's'
yolo_n_weights='weights/yolo26n-depth.pt',
yolo_s_weights='weights/yolo26s-depth.pt',
checkpoint=None,                            # 训练从所选官方权重开始
inference_checkpoint=None,                  # 测试和实拍直接使用所选官方权重
```

- **训练**运行 `python train.py`。加载当前尺寸的本地权重，通过现有固定或可学习掩码重建整图，再计算米制损失。旧的预处理数据也可用于相同采样配置。直接读取原图时保留 `training_input='raw'`。
- **测试和实拍**分别运行 `python evaluate.py`、`python reconstruct_real.py`。要使用微调结果，在 `inference_checkpoint` 填入本仓库生成的 `epoch_XXX.pt`，模型类型、n/s、标定、掩码和中心裁剪均从中恢复，此时无需原始官方权重。没有后端字段的旧训练文件按 DA 回放。
- **继续微调**时，将 `checkpoint` 指向已有训练文件，`yolo_weight_priority=False` 让已训练的张量优先。若只用训练文件初始化，将当前尺寸对应的 `yolo_n_weights` 或 `yolo_s_weights` 设为 `None`。同名同形状张量的加载来源记录在 `weight_load.json`。
- **显存与 BatchNorm**。原尺寸全帧训练若显存紧张，可设 `checkpoint_yolo_activations=True`。YOLO 的 BatchNorm 使用预训练运行统计，未冻结层的仿射参数照常更新。[训练循环](train.py)
- **位置先验**由 `use_coordinate_prior` 控制。YOLO 将原图归一化行列坐标通过零初始化的 1×1 卷积投影为三通道残差，加到灰度输入上。DA 保留 patch token 坐标投影。`use_refiner` 控制两种后端共用的整图整合器。[模型实现](model.py)

两份官方发布权重均已通过 CPU FP32 验证。在相同的 107×119 合成子图上，nano 和 small 的评估态输出与官方模型逐点相同。两种尺寸均完成一次合成 TIFF 数据的训练、每轮测试和实拍流程，独立加载训练 checkpoint 后导出的米制深度与该轮输出逐点相同。另用 3672×5496 合成帧分别验证全幅推理，两个模型均输出 20,181,312 个有限正深度值。真实数据的 3% 准确率及 CUDA 耗时仍需在目标设备测量。

## YOLO 训练使用哪个学习率

**只把默认配置的 `depth_backend` 改为 `'yolo'` 时，骨干网络用 `lr_encoder=1e-6`，多尺度特征融合层和深度头用 `lr_decoder=5e-6`。** nano 和 small 共用这套设置。训练入口按参数组创建 AdamW，学习率在各个 epoch 保持固定。[默认值](settings.py) · [优化器参数组](train.py)

| 参数 | 默认值 | 哪些参数会更新 |
|---|---:|---|
| `lr_encoder` | `1e-6` | YOLO 骨干，要求 `freeze_encoder=False` 且 `freeze_yolo=False` |
| `lr_decoder` | `5e-6` | YOLO 多尺度特征融合层和深度头，要求 `freeze_yolo=False` |
| `lr_extra` | `1e-5` | `use_coordinate_prior=True` 时的坐标投影，以及 `use_refiner=True` 时的整图整合器 |
| `lr_mask` | `1e-3` | `phase_mask_mode='learned'` 时的采样掩码参数 |

如果**只想训练整图整合器**，设置 `freeze_yolo=True`、`use_refiner=True`、`use_coordinate_prior=False` 和 `phase_mask_mode='fixed'`，此时**只有 `lr_extra` 生效**。如果只冻结骨干，设 `freeze_encoder=True`、`freeze_yolo=False`，YOLO 的融合层和深度头继续使用 `lr_decoder`。另一个设置 `lr_calibration` 专用于 DA 相对深度分支。YOLO 的米制标定系数随权重保存为固定值。[冻结逻辑](model.py) · [YOLO 标定实现](yolo_depth.py)

## 大图如何通过模型

以原生高×宽 3672×5496、`phase_grid_xy=[10,7]` 为例。仓库在每个 7×10 的局部网格中按固定掩码分配像素，形成 70 张 525×550 子图。同一子图保留整个视场的稀疏采样。每次送入 6 张，一幅图需要 12 次前向。YOLO 分支把每张子图右侧、底部补齐到 544×576，以满足 32 像素步长；深度头输出 136×144。先用双线性插值（`align_corners=True`）恢复至 544×576，再裁回 525×550，最后按原坐标回填。本次验证逐项检查了回填索引，每个原图像素恰好覆盖一次。[采样与坐标](sampling.py) · [官方网络配置](https://github.com/ultralytics/ultralytics/blob/c4b667b3ea188a487fe02617bdbb6458d596e4ba/ultralytics/cfg/models/26/yolo26-depth.yaml)

若需要训练、测试和实拍都处理全幅，原始数据可设 `expected_hw=None`、`center_crop_hw=None`。仓库默认训练裁剪为 1036×2072。上传原图给官方高层预测接口时，其默认处理路径会缩放输入，再将深度插值回原尺寸。细小深度边缘是否保留下来，取决于进入网络时的分辨率。这里计时使用原生采样间距的子图。[数据几何](data.py) · [官方预测实现](https://github.com/ultralytics/ultralytics/blob/c4b667b3ea188a487fe02617bdbb6458d596e4ba/ultralytics/models/yolo/depth/predict.py)

## 接入前的原型耗时对照

两模型在同一台 arm64 CPU 上顺序运行，PyTorch 2.14.1、FP32、2 个计算线程。输入为合成灰度测量，YOLO 使用官方 nano 深度权重和 Ultralytics 8.4.222，DA 使用仓库 metric ViT-S 的随机初始化和 SDPA。两者均关闭坐标先验与整图整合。计时使用内存中的数据及预先生成的固定坐标。

| 测量项目 | DA ViT-S | YOLO26n-Depth |
|---|---:|---:|
| 整幅 3672×5496 推理，70 张子图，分组大小 6，预热后 1 幅 | 21.56 秒 | 6.50 秒 |
| 单张 525×550 子图，全参数训练更新，预热 1 步后取 3 步中位数 | 1.067 秒 | 0.233 秒 |
| 整幅 3672×5496 的首次全参数训练更新，70 张子图，分组大小 6 | 108.57 秒 | 25.98 秒 |

整帧训练开启分组激活重算，用全部像素计算仓库的米制 L1 和梯度损失。两组均用 AdamW，计入前向、整图损失、反传、梯度裁剪和首次优化器更新。BatchNorm 使用已有运行统计，仿射参数参与更新，以免反向重算再次改变统计量。两组均验证编码器获得有限非零梯度，且更新后首层权重发生变化。此次单步 CPU 对照约 **4.18 倍**，没有计入文件解码、预览导出及轮末评估。合成数据只用于检验尺寸、梯度和耗时，无法衡量真实测量图的 3% 命中率。

官方另有 T4、TensorRT FP16、batch=1 的推理对照，YOLO26n-Depth 在 768×768 为 2.73 ms，DA V2 Small 在 770×770 为 20.99 ms。这个数字只含单次模型推理。您此前的 50 步、16 分钟涉及整帧训练，实际能省多少时间仍取决于训练机上的前向、反向、数据读取和导出。[官方速度对照与测试条件](https://docs.ultralytics.com/tasks/depth/#speed-compared-to-depth-anything-v2)

## 接入时最容易影响 3% 准确率的两处

**输入强度。** 仓库会按黑电平、白电平和增益将 TIFF 测量转成浮点强度。YOLO 分支可将同一张灰度子图扩展为三通道，按预训练输入约定使用 0–1 强度。32 位浮点 TIFF 若存相机计数，须按实际曝光标定设置 `white_level`，避免整幅饱和。已经归一化的输入可直接扩展通道，跳过 DA 专用的 ImageNet 均值、方差变换。[仓库输入转换](data.py) · [官方训练预处理](https://github.com/ultralytics/ultralytics/blob/c4b667b3ea188a487fe02617bdbb6458d596e4ba/ultralytics/models/yolo/detect/train.py)

**训练与推理的深度尺度。** 可反传的底层网络是 `YOLO(weights).model`。训练态返回字典，其中 `depth` 为原始正深度；评估态返回已标定张量。实测 nano 权重的 `cal_a=1`、`cal_b=-0.19384765625`，评估态会将相同原始深度乘 **0.8238**。若直接拿训练态字典算米制损失、再按官方评估态测试，两条路径的尺度差已经超过 3% 容限。YOLO 分支在训练态先计算 `exp(cal_a × log(depth) + cal_b)`，评估态直接使用输出；固定相同特征并切换头部返回模式后，两者最大绝对差为 **2.38×10⁻⁷ m**。训练 checkpoint 同时保存这两个系数。[官方深度头](https://github.com/ultralytics/ultralytics/blob/c4b667b3ea188a487fe02617bdbb6458d596e4ba/ultralytics/nn/modules/head.py#L857-L881)

## 是否值得替换 DA

**速度值得在目标 GPU 上对照，精度需要用真实配对数据判定。** 官方权重学习的是自然 RGB 场景。相位采样改变了灰度测量的邻接关系，深度头还会从子图的四分之一高宽插值回原尺寸，即便回填位置完全正确，细小物体和深度突变处仍可能变平。建议两模型使用相同留出场景、固定掩码、有效像素与显存预算，比较预热后 50 次完整更新的中位耗时、峰值显存、达到同一准确率的总训练时间，同时检查深度边界。

使用现有整图米制预测直接计算 MAE、RMSE、总体及每个 0.1 m 真值分箱内的 `abs(pred−gt)/gt ≤ 0.03` 比例。若需要针对相机拟合全局比例，在独立标定集拟合一次，再固定到测试和实拍。官方示例的 δ₁ 使用 1.25 倍阈值，部分对照还使用单图真值尺度对齐，无法代替这里的绝对米制 3% 命中率。[仓库评价指标](metrics.py) · [官方评价协议](https://docs.ultralytics.com/tasks/depth/)
