_base_ = ['../finetune/flir_m.py' ]


num_classes = _base_.num_classes
num_training_classes = _base_.num_training_classes
img_scale = _base_.img_scale
affine_scale = _base_.affine_scale
max_aspect_ratio = _base_.max_aspect_ratio



train_pipeline = [
    dict(type='MSLoadImagesFromFile'),
    dict(type='LoadAnnotations'),
    dict(type='MSPhotometricDistortion', prob=0.5),
    dict(type='MSExpand', mean=[0, 0, 0], to_rgb=True, prob=0.5),
    dict(type='MSMinIoURandomCrop', min_ious=(0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0), min_crop_size=0.3, prob=0.5),
    dict(type='FilterAnnotations', min_gt_bbox_wh=(1e-2, 1e-2)),
    dict(type='MSResize', scale=(640, 640), keep_ratio=False),
    dict(type='LoadText'),
    dict(type='MSRandomFlip', prob=0.5, direction='horizontal'),
    dict(type='MSPackDetInputs', meta_keys=('img_id', 'img_path_rgb', 'img_path_ir', 'ori_shape', 'img_shape', 'flip',
                    'flip_direction', 'texts')),
]


max_epochs = 100  # Maximum training epochs
train_batch_size_per_gpu = 16
base_lr = 5e-5
save_epoch_intervals = 10
train_dataloader = dict(batch_size=train_batch_size_per_gpu, drop_last=False, dataset=dict(pipeline=train_pipeline))


default_hooks = dict(
    param_scheduler=None,
    checkpoint=dict(
        max_keep_ckpts=1,
        save_best='coco/bbox_mAP_50',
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
        type='TrainableParamsHook',
        ignore_params=[
            'backbone'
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
    )

optim_wrapper = dict(
    optimizer=dict(
        lr=base_lr,
        batch_size_per_gpu=train_batch_size_per_gpu),
    paramwise_cfg=dict(
        custom_keys={
            'logit_scale': dict(weight_decay=0.0),
            'bias': dict(weight_decay=0.0),
        })
    )

find_unused_parameters = True