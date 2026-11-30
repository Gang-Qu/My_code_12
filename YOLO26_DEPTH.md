# YOLO26-Depth 能否处理 3672×5496 的测量图？

**可以。** 用官方 `yolo26n-depth.pt` 替换子图预测器后，验证原型从 70 张互补子图重建出一张 **3672×5496** 深度图，20,181,312 个像素均得到有限正值。相同设置下，合成整帧的首次 CPU 训练更新耗时从 DA 的 **108.57 秒**降至 YOLO 的 **25.98 秒**。因此值得把 nano 作为可选分支实测。当前仓库运行入口仍按 DA 构建模型，单改 `da_weights` 或打开宽松加载无法完成切换。[当前模型](model.py) · [Ultralytics 官方深度任务与权重](https://docs.ultralytics.com/tasks/depth/)

## 大图如何通过模型

以原生高×宽 3672×5496、`phase_grid_xy=[10,7]` 为例。仓库在每个 7×10 的局部网格中按固定掩码分配像素，形成 70 张 525×550 子图。同一子图保留整个视场的稀疏采样。每次送入 6 张，一幅图需要 12 次前向。YOLO 分支把每张子图右侧、底部补齐到 544×576，以满足 32 像素步长；深度头输出 136×144。先用双线性插值（`align_corners=True`）恢复至 544×576，再裁回 525×550，最后按原坐标回填。本次验证逐项检查了回填索引，每个原图像素恰好覆盖一次。[采样与坐标](sampling.py) · [官方网络配置](https://github.com/ultralytics/ultralytics/blob/c4b667b3ea188a487fe02617bdbb6458d596e4ba/ultralytics/cfg/models/26/yolo26-depth.yaml)

若需要训练、测试和实拍都处理全幅，原始数据可设 `expected_hw=None`、`center_crop_hw=None`。仓库默认训练裁剪为 1036×2072。上传原图给官方高层预测接口时，其默认处理路径会缩放输入，再将深度插值回原尺寸。细小深度边缘是否保留下来，取决于进入网络时的分辨率。这里计时使用原生采样间距的子图。[数据几何](data.py) · [官方预测实现](https://github.com/ultralytics/ultralytics/blob/c4b667b3ea188a487fe02617bdbb6458d596e4ba/ultralytics/models/yolo/depth/predict.py)

## 同尺寸实测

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

**训练与推理的深度尺度。** 可反传的底层网络是 `YOLO(weights).model`。训练态返回字典，其中 `depth` 为原始正深度；评估态返回已标定张量。实测 nano 权重的 `cal_a=1`、`cal_b=-0.19384765625`，评估态会将相同原始深度乘 **0.8238**。若直接拿训练态字典算米制损失、再按官方评估态测试，两条路径的尺度差已经超过 3% 容限。原型在训练态先计算 `exp(cal_a × log(depth) + cal_b)`，评估态直接使用输出；固定相同特征并切换头部返回模式后，两者最大绝对差为 **2.38×10⁻⁷ m**。正式训练可将这两个标定系数随权重保存，在列入损失前统一尺度。[官方深度头](https://github.com/ultralytics/ultralytics/blob/c4b667b3ea188a487fe02617bdbb6458d596e4ba/ultralytics/nn/modules/head.py#L857-L881)

正式接入时，子图预测器、优化器参数组和测试/实拍的 checkpoint 加载应一起按模型类型选择；当前的 DA 冻结逻辑、14×14 坐标投影和权重优先级都依赖 DA 结构。固定掩码、整图回填、整图残差模块、有效像素筛选和米制评价可以复用。首个对照可只开启固定掩码和 YOLO 深度预测。[模型](model.py) · [训练入口](train.py) · [测试与实拍权重恢复](reconstruct_real.py)

<details>
<summary>验证原型中的子图预测接口（PyTorch）</summary>

以下函数可放在 YOLO 分支的 `predict_parts` 中调用。一次加载底层网络，输入 `parts` 是已有取点流程产生的浮点张量，形状为 `[B,H,W]`。实测这份发布权重经高层接口载入后，6,355,617 个参数全部处于冻结状态；自定义训练循环要在构建优化器前打开目标层梯度。

```python
import torch.nn.functional as F
from ultralytics import YOLO

def predict_parts_yolo(core, parts):
    h, w = parts.shape[-2:]
    stride = int(core.stride.max())
    padded = F.pad(parts[:, None], (0, -w % stride, 0, -h % stride))
    rgb = padded.expand(-1, 3, -1, -1).contiguous()
    depth = core(rgb)
    if isinstance(depth, dict):
        head = core.model[-1]
        depth = (head.cal_a * depth["depth"].float().log() + head.cal_b).exp()
    depth = F.interpolate(depth.float(), size=rgb.shape[-2:],
                          mode="bilinear", align_corners=True)
    return depth[:, 0, :h, :w]

core = YOLO("weights/yolo26n-depth.pt", task="depth").model.float()
core.requires_grad_(True).train()  # 全参数训练；推理时调用 core.eval()
```

</details>

## 是否值得替换 DA

**速度值得在目标 GPU 上对照，精度需要用真实配对数据判定。** 官方权重学习的是自然 RGB 场景。相位采样改变了灰度测量的邻接关系，深度头还会从子图的四分之一高宽插值回原尺寸，即便回填位置完全正确，细小物体和深度突变处仍可能变平。建议两模型使用相同留出场景、固定掩码、有效像素与显存预算，比较预热后 50 次完整更新的中位耗时、峰值显存、达到同一准确率的总训练时间，同时检查深度边界。

使用现有整图米制预测直接计算 MAE、RMSE、总体及每个 0.1 m 真值分箱内的 `abs(pred−gt)/gt ≤ 0.03` 比例。若需要针对相机拟合全局比例，在独立标定集拟合一次，再固定到测试和实拍。官方示例的 δ₁ 使用 1.25 倍阈值，部分对照还使用单图真值尺度对齐，无法代替这里的绝对米制 3% 命中率。[仓库评价指标](metrics.py) · [官方评价协议](https://docs.ultralytics.com/tasks/depth/)
