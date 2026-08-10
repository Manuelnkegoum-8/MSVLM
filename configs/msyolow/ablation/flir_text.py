_base_ = '../finetune/flir_m.py'
path_model = 'pretrained_weights/yolov8_m_syncbn_fast_8xb16-500e_coco_20230115_192200-c22e560a.pth'

last_stage_out_channels = 768
neck_embed_channels = [128, 256, last_stage_out_channels // 2]
neck_num_heads = [4, 8, last_stage_out_channels // 2 // 32]
deepen_factor = 0.67
widen_factor = 0.75
norm_cfg = dict(type='BN', momentum=0.03, eps=0.001)
max_epochs = 100  # Maximum training epochs
save_epoch_intervals = 5
close_mosaic_epochs = 10  # Close mosaic augmentation from the beginning just for testing TODO: modify mosaic , mixup and HSV
base_lr = 0.01
weight_decay = 0.05
train_batch_size_per_gpu = _base_.train_batch_size_per_gpu


model = dict(
    type='MSYOLODetector',
    init_cfg=dict(type='Pretrained', checkpoint=path_model),
    backbone=dict(  _delete_='True',
                    type='MSYOLOv8CSPDarknet',
                    arch='P5',
                    last_stage_out_channels=last_stage_out_channels,
                    deepen_factor=deepen_factor,
                    widen_factor=widen_factor,
                    norm_cfg=norm_cfg,
                    frozen_stages=4,
                    act_cfg=dict(type='SiLU', inplace=True),
                    ),
    neck=dict(
        _delete_='True',
        type='YOLOv8PAFPN',
        deepen_factor=deepen_factor,
        widen_factor=widen_factor,
        in_channels=[256, 512, last_stage_out_channels],
        out_channels=[256, 512, last_stage_out_channels],
        num_csp_blocks=3,
        norm_cfg=norm_cfg,
        act_cfg=dict(type='SiLU', inplace=True)),
    bbox_head=dict(
        _delete_='True',
        type='YOLOv8Head',
        head_module=dict(
            type='YOLOv8HeadModule',
            num_classes=_base_.num_classes,
            in_channels=[256, 512, last_stage_out_channels],
            widen_factor=widen_factor,
            reg_max=16,
            norm_cfg=norm_cfg,
            act_cfg=dict(type='SiLU', inplace=True),
            ),
        prior_generator=dict(
            type='mmdet.MlvlPointGenerator', offset=0.5, strides=_base_.strides),
        bbox_coder=dict(type='DistancePointBBoxCoder'),
        # scaled based on number of detection layers
        loss_cls=dict(
            type='mmdet.CrossEntropyLoss',
            use_sigmoid=True,
            reduction='none',
            loss_weight=_base_.loss_cls_weight),
        
        loss_bbox=dict(
            type='IoULoss',
            iou_mode='ciou',
            bbox_format='xyxy',
            reduction='sum',
            loss_weight=_base_.loss_bbox_weight,
            return_iou=False),
        loss_dfl=dict(
            type='mmdet.DistributionFocalLoss',
            reduction='mean',
            loss_weight=_base_.loss_dfl_weight)),
)



default_hooks = dict(
    checkpoint=dict(
        max_keep_ckpts=1,
        save_best='coco/bbox_mAP',
        interval=save_epoch_intervals))

custom_hooks = [
    dict(
        type='EMAHook',
        ema_type='ExpMomentumEMA',
        momentum=0.0001,
        update_buffers=True,
        strict_load=False,
        priority=49),
    dict(
        type='mmdet.PipelineSwitchHook',
        switch_epoch=max_epochs - close_mosaic_epochs,
        switch_pipeline=_base_.train_pipeline2),
    dict(
        type='TrainableParamsHook',
        ignore_params=[
            'backbone',
        ]),
    dict(
        type='SaveFewShotMetricHook',
        monitor='coco/bbox_mAP_50',
        rule='greater',
        summary_file='flir_summary.csv'),
]


train_cfg = dict(
    _delete_=True,
    type='EpochBasedTrainLoop',
    max_epochs=max_epochs,
    val_interval=save_epoch_intervals,
    dynamic_intervals=[((max_epochs - close_mosaic_epochs),
                       _base_.val_interval_stage2)]
    )

optim_wrapper = dict(
    optimizer=dict(
        _delete_=True,
        type='SGD',
        lr=base_lr,
        weight_decay=weight_decay,
        momentum=0.937,
        batch_size_per_gpu=train_batch_size_per_gpu),
    paramwise_cfg=dict(
        custom_keys={
            'logit_scale': dict(weight_decay=0.0),
            'bias': dict(weight_decay=0.0)}),
    constructor='YOLOWv5OptimizerConstructor')
