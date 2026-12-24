SETTINGS = dict(
    train_y='data/train/measurement', train_depth='data/train/depth',
    val_y='data/val/measurement', val_depth='data/val/depth',
    real_dir='data/real', prepared_dir='data/prepared_12', output='output',
    train_image_extensions=['.tif', '.tiff'],
    val_image_extensions=['.tif', '.tiff', '.png', '.jpg', '.jpeg', '.bmp'],
    real_image_extensions=['.tif', '.tiff', '.png', '.jpg', '.jpeg', '.bmp'],
    depth_extensions=['.tif', '.tiff'],  # paired train/validation depth labels
    spatial_mode='tiles',  # 'tiles' 连续窗口，'phase' 全图交错采样并按原像素回填
    tile_hw=[588, 812],  # 高、宽。DA 推荐 14 的倍数
    overlap_hw=[140, 140],  # 窗口最小重叠，推理尾窗贴边
    train_batches_per_frame=1,  # 每帧每轮抽几批，每批单独更新一次
    tile_boundary_probability=.25,  # 外侧分区中的起点贴住传感器边缘的概率
    overlap_loss_weight=.05,  # 0 关闭配对，正值时 batch_size 为偶数
    tile_bias_strength=0., tile_bias_limit_m=.5,  # 推理重叠区求解每窗偏差，0 关闭，首次试 .5
    use_global_depth=False,  # DA 和 PSF 系列配合 tiles 可选全图粗深度约束
    global_max_side=672,  # 全图分支长边上限，按比例缩小，不改变原始窗口
    global_loss_weight=.2,  # 全图粗深度的有效面积加权 L1，单位 m
    global_blend=.5,  # 0 仅增加全图监督，1 完整采用低频偏差校正
    global_grid_hw=[2, 3],  # 每窗估计的偏差网格，[1,1] 仅校正一个常量偏移
    inference_global_depth=None,  # 独立推理 None 复现权重，True 用上述参数，False 关全图分支
    report_tile_consistency=True,  # 输出验证/实拍窗口的同位置深度分歧，单位 m
    sensor_hw=None, sim_origin_xy=None,  # 默认读 TIFF 元数据，手填原点按一基 x,y
    inference_geometry='auto',  # 重放原采样可选 'checkpoint'，强制当前配置可选 'settings'
    expected_hw=None,  # tiles 保留像素间距，phase 可设 [H,W] 缩放
    center_crop_hw=None,  # None 全视场，指定 [H,W] 则只处理中心区域
    resize_before_inference_crop=False,  # test/real: center crop native input by default
    phase_grid_xy=[8, 8],  # 仅 phase 使用，[横向,纵向]。3672×5496 → 64 张 459×687
    phase_arch='legacy',  # 'fusion' 在原始传感器上融合 DA 特征和散斑，'legacy' 保留已有模型
    phase_feature_channels=4, phase_fusion_width=24,  # DPT 回填通道、1/4 分辨率融合通道
    phase_use_corr=True,  # 复用 psf_corr_lags 与 psf_noise_floor，False 仅保留局部高频与 DA
    lr_phase_fusion=1e-3, phase_aux_weight=.1,  # 新分支独立学习率，回填粗深度辅助 L1 权重
    training_input='raw',  # tiles 使用 raw。phase 也可选 prepared
    phase_mask_mode='fixed', phase_mask_seed=41,  # fixed 固定随机互补，regular 等间距，learned 学习互换
    phase_refine_rows=256,  # fusion 或旧 use_refiner 分条行数，fusion 要求 4 的倍数，0 整图
    mask_tile_hw=[16, 16],  # in grid cells; learned switches shared across frames
    lr_mask=1e-3,  # 仅 legacy learned 有效。设 0 固定现有开关，跳过代理梯度
    save_sampling_preview=False,  # phase 额外导出首帧子图和逐点坐标，整图结果独立保存

    black_level=0., white_level=None, gain=1., input_encoding='linear',
    sim_camera_profile='',  # 默认训练/验证读线性 float TIFF。仅使用 camera_uint16 时填写标定 JSON
    real_camera_profile='',  # 填 My_code_11/run_detector_calibration.py 输出的 camera_profile.json
    real_origin_xy=None,  # 全传感器原图留空。已裁小的原始 TIFF 填一基 (x,y)
    real_black_dn=None, real_dn_per_unit=None, real_white_dn=65504.,  # 无 JSON 时可手动成对给出
    repair_hot_pixels=True,  # 候选热像素用邻域有效中位数替换
    min_train_depth_percent=80.,  # train and test: minimum percent of crop pixels with in-range GT (inclusive)
    dataset_audit=False,  # True generates the full pre-training depth-range report
    depth_scale=1., depth_min=.6, depth_max=9.,
    train_depth_policy='ignore',  # 'clip' 将有限正越界训练标签夹到边界。仅 raw，评价始终用量程内真值
    report_test_endpoints=True,  # 测试集另报越界点到量程端点的偏差，不计入 MAE / delta / 3%
    depth_backend='da',  # 'da'、'yolo'、'psf_lite'、'psf_corr' 或 'psf_dpt'
    psf_dpt_width=32, lr_psf_dpt=3e-4, freeze_psf_dpt=False,
    psf_dpt_use_corr=True,  # 关闭后仍保留图像编码、低分辨率自注意力和 DPT 式多尺度解码
    checkpoint_psf_dpt_activations='auto',
    psf_corr_width=16, lr_psf_corr=3e-4, freeze_psf_corr=False,
    checkpoint_psf_corr_activations='auto',
    psf_corr_lags=[2, 3, 5, 7],  # 分别在 2、4 像素尺度取四方向相关
    psf_noise_floor=.01,  # 线性测量单位，抑制低纹理区域的噪声放大
    psf_depth_bins=43,  # 含 depth_min 与 depth_max。0.6–9 m 时相邻中心间隔 0.2 m
    psf_flat_threshold_m=.02, psf_flat_weight=.3,
    psf_multiscale_weight=.25, psf_bin_weight=.1,
    psf_texture_weight=0.,  # 有同深度不同纹理的第二套仿真测量时可设 .1
    psf_texture_y='', psf_texture_depth='',  # 对齐的同名测量和真值，真值可共用 train_depth
    psf_lite_width=16, lr_psf_lite=3e-4,  # 小模型编码器、解码器及坐标层独立于 DA 微调学习率
    psf_lite_contrast_gain=0.,  # 0 保持旧输入。实验组可设 4，局部高频增强仅送入编码器
    checkpoint_psf_lite_activations='auto', freeze_psf_lite=False,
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
    use_coordinate_prior=True, use_refiner=False,  # tiles、phase fusion 使用全传感器坐标。fusion 自带修复头
    freeze_encoder=False, freeze_da=False, attention_backend='sdpa',
    device='cuda', batch_size=2, inference_batch_size=1, epochs=20,  # tiles 每批窗口数，phase 每次并行子图数
    inference_precision='float32',  # 'float16' / 'bfloat16' enable CUDA autocast for reconstruction
    fast_reconstruction_export=False,  # uncompressed NPZ and low-compression full-resolution PNG
    profile_train_steps=0,  # e.g. 10: synchronized per-stage times for first N training updates
    profile_tile_steps_per_epoch=0,  # 设 10 可区分首轮筛图与后续按窗读取的耗时
    train_prefetch=True,  # overlap one CPU frame read with current training step
    tile_mmap=True,  # TIFF 局部读开关，False 强制整图读取
    tile_read_mode='bands',  # 'bands' 连续行带读取，'mmap' 使用原来的逐行内存映射
    cache_train_filter=True,  # 复用相同文件与设置的筛查结果，不缓存图像
    tile_accum_steps=1,  # 每几批更新一次参数。设 4 且每帧抽 1 批时可累积 4 张不同场景
    profile_reconstruction=False,  # per-frame read, inference, metrics and export wall times
    lr_encoder=1e-6, lr_decoder=5e-6, lr_extra=1e-5, seed=41,
    lr_scheduler='none',  # 'plateau' 按 val_y / val_depth 的整图结果调节，'none' 固定
    plateau_metric='mae_m',  # mae_m / loss 越低越好，delta1 / accuracy_3pct 越高越好
    plateau_factor=.5, plateau_patience=5, plateau_threshold=.001, plateau_min_ratio=.05,
    checkpoint_da_activations='auto',  # auto 仅 phase 训练分批重算，亦可明确设 True 或 False
    checkpoint_yolo_activations='auto',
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
    from global_depth import validate_global
    validate_global(c, training=training)
    arch = c.get('phase_arch', 'legacy')
    if arch not in ('legacy', 'fusion'):
        raise ValueError("phase_arch must be 'legacy' or 'fusion'")
    if arch == 'fusion':
        from phase_fusion import validate_fusion
        validate_fusion(c)
    if type(c.get('report_test_endpoints', False)) is not bool:
        raise ValueError('report_test_endpoints must be True or False')
    if training:
        from data import clip_training_depth
        clip_training_depth(c)
    if c.get('depth_backend') in ('psf_corr', 'psf_dpt'):
        if c['depth_backend'] == 'psf_dpt':
            from psf_dpt import validate_dpt
            validate_dpt(c)
        else:
            from psf_corr import validate_corr
            validate_corr(c)
        if training:
            from psf_losses import validate_corr_losses
            validate_corr_losses(c)
            if c.get('psf_texture_weight', 0.) and not (c.get('psf_texture_y') and c.get('psf_texture_depth')):
                raise ValueError('psf_texture_weight > 0 requires psf_texture_y and psf_texture_depth')
    elif training and c.get('psf_texture_weight', 0.):
        raise ValueError("psf_texture_weight requires depth_backend='psf_corr' or 'psf_dpt'")
    if not tiled(c):
        from sampling import phase_plan
        phase_plan((1, 1), c.get('phase_grid_xy', [4, 2]))
        if c.get('phase_mask_mode', 'fixed') not in ('regular', 'fixed', 'learned'):
            raise ValueError("phase_mask_mode must be 'regular', 'fixed' or 'learned'")
        rows = c.get('phase_refine_rows', 0)
        if type(rows) is not int or rows < 0:
            raise ValueError('phase_refine_rows must be a nonnegative integer')
        if training and (type(c['batch_size']) is not int or c['batch_size'] < 1):
            raise ValueError('phase batch_size must be a positive integer')
        return
    from tile_inference import tile_plan
    from tile_bias import validate_tile_bias
    validate_tile_bias(c)
    tile_plan((1, 1), c)
    if c.get('expected_hw') is not None or c.get('resize_before_inference_crop', False):
        raise ValueError("spatial_mode='tiles' requires expected_hw=None and "
                         "resize_before_inference_crop=False to preserve PSF scale")
    if c.get('phase_mask_mode', 'fixed') not in ('fixed', 'regular'):
        raise ValueError("phase_mask_mode='learned' only applies to spatial_mode='phase'")
    if training:
        for key in ('train_prefetch', 'tile_mmap', 'cache_train_filter'):
            if key in c and type(c[key]) is not bool:
                raise ValueError(f'{key} must be True or False')
        if c.get('tile_read_mode', 'mmap') not in ('mmap', 'bands'):
            raise ValueError("tile_read_mode must be 'mmap' or 'bands'")
        if type(c.get('tile_accum_steps', 1)) is not int or c.get('tile_accum_steps', 1) < 1:
            raise ValueError('tile_accum_steps must be a positive integer')
        if c.get('training_input') != 'raw':
            raise ValueError("spatial_mode='tiles' requires training_input='raw'. "
                             "Use spatial_mode='phase' for prepared mask caches.")
        from tile_training import validate_training_windows
        validate_training_windows(c)
