_base_ = 'flir_m.py'

class_name = ('person', 'car', 'bus', 'motorcycle', 'traffic light', 'truck')
metainfo = dict(classes=class_name, palette=[(220, 20, 60), (0, 0, 142), (220, 20, 60)])
# hyper-parameters
num_classes = 6
num_training_classes = 6
root = 'datasets/M3FD/'

model = dict(
    num_train_classes=num_training_classes,
    num_test_classes=num_classes,      
    bbox_head=dict(
                   head_module=dict(num_classes=num_training_classes)
                     ),
    train_cfg=dict(assigner=dict(num_classes=num_training_classes))
)



train_dataset = dict(
    dataset=dict(
        data_root=root,
        ann_file='Coco_annotations/train.json',
        data_prefix=dict(img_rgb='visible/train', img_ir='infrared/train'),
        key_rgb='file_name',
        key_ir='file_name',
        metainfo=metainfo,
    ),
    class_text_path='data/texts/m3fd.json',
) 

train_dataloader = dict(dataset=train_dataset)


val_dataset = dict(
    dataset=dict(
        data_root=root,
        ann_file='Coco_annotations/val.json',
        data_prefix=dict(img_rgb='visible/test', img_ir='infrared/test'),
        key_rgb='file_name',
        key_ir='file_name',
        metainfo=metainfo,
    ),
    class_text_path='data/texts/m3fd.json',
) 

val_dataloader = dict(dataset=val_dataset)

test_dataloader = val_dataloader


# evaluation settings
val_evaluator = dict(
    _delete_=True,
    type='MyCocoMetric',
    classwise=True,
    proposal_nums=(100, 1, 10),
    ann_file=root + 'Coco_annotations/val.json',
    metric='bbox')
test_evaluator = val_evaluator
