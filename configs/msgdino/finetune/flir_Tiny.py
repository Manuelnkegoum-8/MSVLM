_base_ = '../pretrain/mm_grounding_dino_swin-t_pretrain_obj365.py'

custom_imports = dict(
    imports=['msgdino', 'fusion_modules'],
    allow_failed_imports=False)

class_name = ('bicycle', 'car', 'person')
metainfo = dict(classes=class_name, palette=[(0, 0, 150), (0, 140, 0), (200, 0, 0)])
# TODO delete the class_text_path in the dataset since  not used because we directly use the metainfo
num_classes = 3
num_training_classes = 3
data_root = 'datasets/FLIR/'
eval_size = (640, 640)

train_pipeline = [
    dict(type='LoadMSImagesFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='MSExpand', mean=[0., 0., 0.], to_rgb=False, prob=0.5),
    dict(type='MSMinIoURandomCrop', min_ious=(0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0), min_crop_size=0.3),
    dict(type='FilterAnnotations', min_gt_bbox_wh=(1e-2, 1e-2)),
    dict(type='MSRandomFlip', prob=0.5, direction='horizontal'),
    dict(type='RandomChoiceResize',
            scales=[ (480, 480), (512, 512), (544, 544), (576, 576),
                     (608, 608), (640, 640), (640, 640), (640, 640),
                      (640, 640),(640, 640),(672, 672), (704, 704),
                     (768, 768), (800, 800), (832, 832), (864, 864),
                     (896, 896), (928, 928), (960, 960), (992, 992),
                     (1024, 1024)
                     ],
            resize_type='MSResize',
            keep_ratio=False),
    dict(
        type='MSPackDetInputs',
        meta_keys=('img_id', 'img_path_rgb', 'img_path_ir', 'ori_shape', 'img_shape',
                   'scale_factor', 'flip', 'flip_direction', 'text',
                   'custom_entities'))
]




train_dataloader = dict(
    batch_size=4,
    dataset=dict(
        _delete_=True,
        type='MSCocoDataset',
        key_rgb='file_name_RGB',
        key_ir='file_name_IR',
        data_root=data_root,
        metainfo=metainfo,
        #class_text_path='data/texts/flir.json',
        ann_file='Coco_annotations/train2.json',
        data_prefix=dict(img_rgb='JPEGImages/', img_ir='JPEGImages/'),
        return_classes=True,
        filter_cfg=dict(filter_empty_gt=False, min_size=32),
        pipeline=train_pipeline))

test_pipeline = [
    dict(
        type='LoadMSImagesFromFile', backend_args=None,
        imdecode_backend='pillow'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='MSFixScaleResize',
        scale=eval_size,
        keep_ratio=False,
        backend='pillow'),
    dict(
        type='MSPackDetInputs',
        meta_keys=('img_id', 'img_path_rgb', 'img_path_ir', 'ori_shape', 'img_shape',
                   'scale_factor', 'text', 'custom_entities'))
]


# TODO modify the transforms

val_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='MSCocoDataset',
        data_root=data_root,
        metainfo=metainfo,
        class_text_path='data/texts/flir.json',
        key_rgb='file_name_RGB',
        key_ir='file_name_IR',
        ann_file='Coco_annotations/val2.json',
        data_prefix=dict(img_rgb='JPEGImages/', img_ir='JPEGImages/'),
        test_mode=True,
        pipeline=test_pipeline,
        return_classes=True,
    ))
test_dataloader = val_dataloader


# SINCE WE FREEZE THE BACKBONE + TEXT ENCODER + CHANNEL MAPPER NO NEED TO SET DIFFERENT LR
# FOR DIFFERENT PARTS OF THE MODEL



optim_wrapper = dict(
    _delete_=True,
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=0.00005, weight_decay=0.0001),
    clip_grad=dict(max_norm=0.1, norm_type=2),
    paramwise_cfg=dict(custom_keys={
        'absolute_pos_embed': dict(decay_mult=0.),
        'backbone': dict(lr_mult=0.),
        'language_model': dict(lr_mult=0.),
    })
    )

# learning policy
max_epochs = 30
param_scheduler = [
    dict(
        type='MultiStepLR',
        begin=0,
        end=max_epochs,
        by_epoch=True,
        milestones=[25],
        gamma=0.1)
]
train_cfg = dict(max_epochs=max_epochs, val_interval=1)

default_hooks = dict(checkpoint=dict(max_keep_ckpts=1, save_best='coco/bbox_mAP'), visualization=dict(dataset_meta=metainfo))
custom_hooks = [
        dict(
        type='TrainableParamsHook',
        ignore_params=[
            'language_backbone', 'backbone'
        ]),
]
find_unused_parameters = True

val_evaluator = dict(
    _delete_=True,
    type='MyCocoMetric',
    classwise=True,
    proposal_nums=(100, 1, 10),
    ann_file=data_root + 'Coco_annotations/val2.json',
    metric='bbox',)
test_evaluator = val_evaluator
