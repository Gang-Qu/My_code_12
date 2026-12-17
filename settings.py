SETTINGS = dict(
    train_y='data/train/measurement', train_depth='data/train/depth',
    val_y='data/val/measurement', val_depth='data/val/depth',
    real_dir='data/real', prepared_dir='data/prepared_12', output='output',
    train_image_extensions=['.tif', '.tiff'],
    val_image_extensions=['.tif', '.tiff', '.png', '.jpg', '.jpeg', '.bmp'],
    real_image_extensions=['.tif', '.tiff', '.png', '.jpg', '.jpeg', '.bmp'],
    depth_extensions=['.tif', '.tiff'],  # paired train/validation depth labels
    spatial_mode='tiles',  # tiles 连续原生窗口，phase 复现旧交错采样
    tile_hw=[588, 812],  # 高、宽。DA 推荐 14 的倍数
    overlap_hw=[140, 140],  # 窗口最小重叠，推理尾窗贴边
    train_batches_per_frame=1,  # 每帧每轮抽几批，每批单独更新一次
    tile_boundary_probability=.25,  # 外侧分区中的起点贴住传感器边缘的概率
    overlap_loss_weight=.05,  # 0 关闭配对，正值时 batch_size 为偶数
    sensor_hw=None, sim_origin_xy=None,  # 默认读 TIFF 元数据，手填原点按一基 x,y
    inference_geometry='auto',  # auto 新模型使用当前窗口，旧模型按存档。另可选 settings / checkpoint
    expected_hw=None,  # tiles 保留像素间距，phase 可设 [H,W] 缩放
    center_crop_hw=None,  # None 全视场，指定 [H,W] 则只处理中心区域
    resize_before_inference_crop=False,  # test/real: center crop native input by default
    phase_grid_xy=[4, 2],  # 仅 phase 使用，横向、纵向
    training_input='raw',  # tiles 使用 raw。phase 也可选 prepared
    phase_mask_mode='fixed', phase_mask_seed=41,  # 'fixed' or 'learned'
    mask_tile_hw=[16, 16],  # in grid cells; learned switches shared across frames
    lr_mask=1e-3,
    save_sampling_preview=True,  # first raw test frame of each epoch

    black_level=0., white_level=None, gain=1., input_encoding='linear',
    sim_camera_profile='',  # 默认训练/验证读线性 float TIFF。仅使用 camera_uint16 时填写标定 JSON
    real_camera_profile='',  # 填 My_code_11/run_detector_calibration.py 输出的 camera_profile.json
    real_origin_xy=None,  # 全传感器原图留空。已裁小的原始 TIFF 填一基 (x,y)
    real_black_dn=None, real_dn_per_unit=None, real_white_dn=65504.,  # 无 JSON 时可手动成对给出
    repair_hot_pixels=True,  # 候选热像素用邻域有效中位数替换
    min_train_depth_percent=80.,  # train and test: minimum percent of crop pixels with in-range GT (inclusive)
    dataset_audit=False,  # True generates the full pre-training depth-range report
    depth_scale=1., depth_min=.6, depth_max=9.,
    depth_backend='da',  # 'da' or 'yolo'; old checkpoints default to DA
    yolo_size='n',  # 'n' or 's'; only the selected local weight file is opened
    yolo_n_weights='weights/yolo26n-depth.pt', yolo_s_weights='weights/yolo26s-depth.pt',
    yolo_weight_priority=True, freeze_yolo=False,
    da_model_type='metric',  # DA only: 'metric' or 'relative'
    relative_da_weights='weights/depth_anything_v2_vits.pth', lr_calibration=1e-3,
    encoder='vits', metric_max_depth=20.,
    da_weights='weights/depth_anything_v2_metric_hypersim_vits.pth',
    checkpoint=None,  # optional My_code_12 training checkpoint (.pt)
    inference_checkpoint=None,  # evaluation/real: None uses selected pretrained weights directly
    da_weight_priority=True,  # with both files, official DA overrides checkpoint DA
    strict_weight_load=False,  # training: copy tensors with matching names and shapes
    strict_inference_weights=True,  # standalone evaluation/real: set False to allow partial replay
    use_coordinate_prior=True, use_refiner=False,  # tiles 注入全传感器绝对坐标，初始权重为零
    freeze_encoder=False, freeze_da=False, attention_backend='sdpa',
    device='cuda', batch_size=2, inference_batch_size=1, epochs=20,  # tiles 每批连续窗口数
    inference_precision='float32',  # 'float16' / 'bfloat16' enable CUDA autocast for reconstruction
    fast_reconstruction_export=False,  # uncompressed NPZ and low-compression full-resolution PNG
    profile_train_steps=0,  # e.g. 10: synchronized per-stage times for first N training updates
    train_prefetch=False,  # overlap one CPU frame read with current training step
    profile_reconstruction=False,  # per-frame read, inference, metrics and export wall times
    lr_encoder=1e-6, lr_decoder=5e-6, lr_extra=1e-5, seed=41,
    lr_scheduler='none',  # 'plateau' 按 val_y / val_depth 的整图结果调节，'none' 固定
    plateau_metric='mae_m',  # mae_m / loss 越低越好，delta1 / accuracy_3pct 越高越好
    plateau_factor=.5, plateau_patience=5, plateau_threshold=.001, plateau_min_ratio=.05,
    checkpoint_da_activations=False,  # DA: recompute microbatches on backward
    checkpoint_yolo_activations=False,  # YOLO: enable for memory-limited full-frame training
    amp=True, amp_dtype='float16', depth_l1_weight=1., depth_edge_weight=.1,
    test_export_every=1,  # full-resolution test files every N epochs and the final epoch
    test_save_npz=True,  # False 只关闭仿真测试 NPZ，保留 PNG、米制 TIFF 和指标
    standalone_eval_split='test',  # 仅 evaluate.py，'train' 用现有权重评估原始训练集整图，只存统计
    real_each_epoch=False, train_save_every=200,  # 每轮第 1 步和每 N 步保存当前帧整图，0 关闭
    train_eval_every=5,  # 每 N 轮使用本轮最终权重重新评估训练集整图，0 关闭
    train_eval_max_frames=None,  # None 全部合格帧，正整数则按 seed 固定抽取至多该数量
)


def tiled(c):
    mode = c.get('spatial_mode', 'phase')  # Old checkpoints predate spatial_mode.
    if mode not in ('tiles', 'phase'):
        raise ValueError(f"spatial_mode={mode!r} must be 'tiles' or 'phase'")
    return mode == 'tiles'


def validate_spatial(c, *, training=False):
    if not tiled(c):
        return
    from tile_inference import tile_plan
    tile_plan((1, 1), c)
    if c.get('expected_hw') is not None or c.get('resize_before_inference_crop', False):
        raise ValueError("spatial_mode='tiles' requires expected_hw=None and "
                         "resize_before_inference_crop=False to preserve PSF scale")
    if c.get('phase_mask_mode', 'fixed') != 'fixed':
        raise ValueError("phase_mask_mode='learned' only applies to spatial_mode='phase'")
    if training:
        if c.get('training_input') != 'raw':
            raise ValueError("spatial_mode='tiles' requires training_input='raw'. "
                             "Use spatial_mode='phase' for prepared mask caches.")
        from tile_training import validate_training_windows
        validate_training_windows(c)
