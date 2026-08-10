_base_ = '../finetune/m3fd_Tiny.py'
train_dataloader = dict(batch_size=1)

optim_wrapper = dict(
    optimizer=dict(type='AdamW', lr=0.00001, weight_decay=0.0001),
    accumulative_counts=2,
    )

# learning policy
max_epochs = 50
param_scheduler = [
    dict(
        type='MultiStepLR',
        begin=0,
        end=max_epochs,
        by_epoch=True,
        milestones=[45],
        gamma=0.1)
]
train_cfg = dict(max_epochs=max_epochs, val_interval=10)
default_hooks = dict(checkpoint=dict(max_keep_ckpts=1, save_best='coco/bbox_mAP_50', interval=10))
custom_hooks = [
        dict(
        type='TrainableParamsHook',
        ignore_params=[
            'language_backbone', 'backbone',
            'dyhead_tower.*attention',
            'dyhead_tower.*intermediate',
            'dyhead_tower.*output',
            'dyhead_tower_ir.*attention',
            'dyhead_tower_ir.*intermediate',
            'dyhead_tower_ir.*output',
        ]),
    dict(type='SaveFewShotMetricHook', monitor='coco/bbox_mAP_50', rule='greater', summary_file='m3fd_fewshot.csv')
]
find_unused_parameters = True
