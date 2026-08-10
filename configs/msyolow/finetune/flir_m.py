_base_ = ['../pretrain/yolov8m.py' ]
custom_imports = dict(
    imports=['yolo_world', 'fusion_modules'],
    allow_failed_imports=False)

class_name = ('bicycle', 'car', 'person')
metainfo = dict(classes=class_name, palette=[(0, 0, 150), (0, 140, 0), (200, 0, 0)])
# hyper-parameters
num_classes = 3
num_training_classes = 3
max_epochs = 30  # Maximum training epochs
close_mosaic_epochs = 30  # Close mosaic augmentation from the beginning just for testing TODO: modify mosaic , mixup and HSV
save_epoch_intervals = 1
text_channels = 512
deepen_factor = 0.67
widen_factor = 0.75

last_stage_out_channels = 768
neck_embed_channels = [128, 256, last_stage_out_channels // 2]
neck_num_heads = [4, 8, last_stage_out_channels // 2 // 32]
base_lr = 2e-4
weight_decay = 0.05
train_batch_size_per_gpu = 8
path_model = 'pretrained_weights/m_stage1-7e1e5299.pth'
text_model_name = 'openai/clip-vit-base-patch32'
persistent_workers = False
min_area_ratio = 0.01  # YOLOv5RandomAffine
norm_cfg = dict(type='BN', momentum=0.03, eps=0.001)  # Normalization config
strides = [8, 16, 32]  # P3, P4, P5
img_scale = (640, 640)  # Input image size for testing (height, width)
affine_scale = 0.5  # YOLOv5RandomAffine scaling ratio
# YOLOv5RandomAffine aspect ratio of width and height thres to filter bboxes
max_aspect_ratio = 100


root = 'datasets/FLIR/'

# model settings
model = dict(
    type='MSYOLOWorldDetector',
    init_cfg=dict(type='Pretrained', checkpoint=path_model),
    num_train_classes=num_training_classes,
    num_test_classes=num_classes,
    data_preprocessor=dict(type='MSYOLOWDetDataPreprocessor'),
    fusion_cfg=dict(
        type='SimpleFusion',
        in_channels=[192, 384, 576], 
        num_heads=[4, 8, 12],
        num_blocks=[1, 1, 1],
        text_dim=512
    ),
    backbone=dict(
                _delete_=True,
                type='MultiModalMSYOLOBackbone',
                image_model=dict(
                    type='MSYOLOv8CSPDarknet',
                    arch='P5',
                    last_stage_out_channels=last_stage_out_channels,
                    deepen_factor=deepen_factor,
                    widen_factor=widen_factor,
                    norm_cfg=norm_cfg,
                    frozen_stages=4,
                    act_cfg=dict(type='SiLU', inplace=True),
                    ),
                frozen_stages=4,
                text_model=dict(
                    type='HuggingCLIPLanguageBackbone',
                    model_name=text_model_name,
                    frozen_modules=['all'])),
    neck=dict(type='YOLOWorldPAFPN',
              guide_channels=text_channels,
              embed_channels=neck_embed_channels,
              num_heads=neck_num_heads,
              deepen_factor=deepen_factor,
              block_cfg=dict(type='MaxSigmoidCSPLayerWithTwoConv'),
             ),       
          
    bbox_head=dict(type='YOLOWorldHead',
                   head_module=dict(type='YOLOWorldHeadModule',
                                    use_bn_head=True,
                                    embed_dims=text_channels,
                                    num_classes=num_training_classes)
                     ),
    train_cfg=dict(assigner=dict(num_classes=num_training_classes)))

pre_transform = [
    dict(type='MSLoadImagesFromFile'),
    dict(type='LoadAnnotations'),
]

mosaic_affine_transform = [
     dict(
        type='MSMosaic',
        img_scale=img_scale,
        pad_val=114.0,
        pre_transform=pre_transform),
    dict(
        type='MSYOLOv5RandomAffine',
        max_rotate_degree=0.0,
        max_shear_degree=0.0,
        scaling_ratio_range=(1 - affine_scale, 1 + affine_scale),
        max_aspect_ratio=max_aspect_ratio,
        # img_scale is (width, height)
        border=(-img_scale[0] // 2, -img_scale[1] // 2),
        border_val=(114, 114, 114)),
]

train_pipeline = [
    *pre_transform,
    *mosaic_affine_transform,
    dict(type='MSYOLOv5KeepRatioResize', scale=img_scale),
    dict(type='MSLetterResize',
         scale=img_scale,
         pad_val=dict(img=114),
         allow_scale_up=True),
    dict(type='MSPhotometricDistortion', prob=0.5),
    dict(type='MSRandomFlip', prob=0.5, direction='horizontal'),
    dict(type='LoadText'),
    dict(type='MSPackDetInputs', meta_keys=('img_id', 'img_path_rgb', 'img_path_ir', 'ori_shape', 'img_shape', 'flip',
                    'flip_direction', 'texts')),
]

train_pipeline2 = [
    *pre_transform,
    dict(type='MSPhotometricDistortion', prob=0.5),
    dict(type='MSYOLOv5KeepRatioResize', scale=img_scale),
    dict(type='MSLetterResize',
         scale=img_scale,
         pad_val=dict(img=114),
         allow_scale_up=True),
    dict(
        type='MSYOLOv5RandomAffine',
        max_rotate_degree=0.0,
        max_shear_degree=0.0,
        max_translate_ratio=0.05,
        scaling_ratio_range=(1 - affine_scale, 1 + affine_scale),
        max_aspect_ratio=max_aspect_ratio,
        # img_scale is (width, height)
        border=(0, 0),
        border_val=(114, 114, 114)),
    dict(type='MSRandomFlip', prob=0.5, direction='horizontal'),
    dict(type='LoadText'),
    dict(type='MSPackDetInputs', meta_keys=('img_id', 'img_path_rgb', 'img_path_ir', 'ori_shape', 'img_shape', 'flip',
                    'flip_direction', 'texts')),
]

test_pipeline = [
    dict(type='MSLoadImagesFromFile'),
    dict(type='MSYOLOv5KeepRatioResize', scale=img_scale),
    dict(
        type='MSLetterResize',
        scale=img_scale,
        allow_scale_up=True,
        pad_val=dict(img=114)
        ),
    dict(type='LoadAnnotations'),
    dict(type='LoadText'),
    dict(type='MSPackDetInputs', meta_keys=('img_id', 'img_path_rgb', 'img_path_ir', 'ori_shape', 
                                            'img_shape', 'scale_factor', 'pad_param', 'texts')),
]




train_dataset = dict(
    _delete_=True,
    type='MultiModalDataset',
    dataset=dict(
        type='MSDataset',
        data_root=root,
        ann_file='Coco_annotations/train2.json',
        data_prefix=dict(img_rgb='JPEGImages/', img_ir='JPEGImages/'),
        key_rgb='file_name_RGB',
        key_ir='file_name_IR',
        metainfo=metainfo,
        filter_cfg=dict(filter_empty_gt=False, min_size=32)),
    class_text_path='data/texts/flir.json',
    pipeline=train_pipeline)

train_dataloader = dict(
    persistent_workers=persistent_workers,
    batch_size=train_batch_size_per_gpu,
    collate_fn=dict(type='yolow_collate'),
    dataset=train_dataset)


val_dataset = dict(
    _delete_=True,
    type='MultiModalDataset',
    dataset=dict(
        type='MSDataset',
        data_root=root,
        ann_file='Coco_annotations/val2.json',
        data_prefix=dict(img_rgb='JPEGImages/', img_ir='JPEGImages/'),
        key_rgb='file_name_RGB',
        key_ir='file_name_IR',
        metainfo=metainfo,
        filter_cfg=dict(filter_empty_gt=False, min_size=32)),
    class_text_path='data/texts/flir.json',
    pipeline=test_pipeline) 

val_dataloader = dict(
    persistent_workers=persistent_workers,
    batch_size=1,
    dataset=val_dataset)

test_dataloader = val_dataloader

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
        switch_pipeline=train_pipeline2),
    dict(
        type='TrainableParamsHook',
        ignore_params=[
            'backbone'
        ]),
]

train_cfg = dict(
    type='EpochBasedTrainLoop',
    max_epochs=max_epochs,
    val_interval=1,
    dynamic_intervals=[((max_epochs - close_mosaic_epochs),
                       _base_.val_interval_stage2)]
    )



optim_wrapper = dict(
    optimizer=dict(
        _delete_=True,
        type='AdamW',
        lr=base_lr,
        weight_decay=weight_decay,
        batch_size_per_gpu=train_batch_size_per_gpu),
    paramwise_cfg=dict(
        custom_keys={
                     'logit_scale': dict(weight_decay=0.0),
            'bias': dict(weight_decay=0.0)}),
    constructor='YOLOWv5OptimizerConstructor')




# evaluation settings
val_evaluator = dict(
    _delete_=True,
    type='MyCocoMetric',
    classwise=True,
    proposal_nums=(100, 1, 10),
    ann_file=root + 'Coco_annotations/val2.json',
    metric='bbox')
test_evaluator = val_evaluator
find_unused_parameters = True
