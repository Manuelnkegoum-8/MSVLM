_base_ = 'flir_Big.py'
class_name = ('person', 'car', 'bus', 'motorcycle', 'traffic light', 'truck')
metainfo = dict(classes=class_name, palette=[(220, 20, 60), (0, 0, 142), (220, 20, 60)])
# TODO delete the class_text_path in the dataset since  not used because we directly use the metainfo
num_classes = 6
num_training_classes = 6
data_root = 'datasets/M3FD/'
eval_size = (640, 640)


train_dataloader = dict(
    batch_size=4,
    dataset=dict(
        key_rgb='file_name',
        key_ir='file_name',
        data_root=data_root,
        metainfo=metainfo,
        ann_file='Coco_annotations/train.json',
        data_prefix=dict(img_rgb='visible/train/', img_ir='infrared/train/'),))


# TODO modify the transforms

val_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        data_root=data_root,
        metainfo=metainfo,
        key_rgb='file_name',
        key_ir='file_name',
        ann_file='Coco_annotations/train.json',
        data_prefix=dict(img_rgb='visible/train/', img_ir='infrared/train/'),
    ))
test_dataloader = val_dataloader


# SINCE WE FREEZE THE BACKBONE + TEXT ENCODER + CHANNEL MAPPER NO NEED TO SET DIFFERENT LR
# FOR DIFFERENT PARTS OF THE MODEL


val_evaluator = dict(
    _delete_=True,
    type='MyCocoMetric',
    classwise=True,
    proposal_nums=(100, 1, 10),
    ann_file=data_root + 'Coco_annotations/val.json',
    metric='bbox',)
test_evaluator = val_evaluator
