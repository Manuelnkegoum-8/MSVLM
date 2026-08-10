import numpy as np
import torch
from mmcv.ops import box_iou_rotated
from mmdet.evaluation import average_precision
from terminaltables import AsciiTable
from mmengine.evaluator import BaseMetric
from mmengine.logging import MMLogger, print_log
from mmdet.registry import METRICS


def compute_tp_fp(det, gt, ious, iou_thr):
    M = det.shape[0]
    N = gt.shape[0]
    tp = np.zeros(M, dtype=np.float32)
    fp = np.zeros(M, dtype=np.float32)

    if N == 0:
        fp[:] = 1
        return tp, fp

    iou_max = ious.max(axis=1)
    iou_argmax = ious.argmax(axis=1)
    order = np.argsort(-det[:, -1])
    gt_used = np.zeros(N, dtype=bool)

    for i in order:
        if iou_max[i] >= iou_thr:
            g = iou_argmax[i]
            if not gt_used[g]:
                tp[i] = 1
                gt_used[g] = True
            else:
                fp[i] = 1
        else:
            fp[i] = 1

    return tp, fp


def eval_rbbox_map_fast(det_results, annotations, iou_thrs):
    num_imgs = len(det_results)
    num_classes = len(det_results[0])
    class_results = {thr: [] for thr in iou_thrs}

    for c in range(num_classes):
        cls_dets = [img[c] for img in det_results]
        cls_gts = []
        for ann in annotations:
            m = ann['labels'] == c
            cls_gts.append(ann['bboxes'][m])

        ious_per_img = []
        for det, gt in zip(cls_dets, cls_gts):
            if len(det) == 0 or len(gt) == 0:
                ious_per_img.append(None)
            else:
                ious_per_img.append(
                    box_iou_rotated(
                        torch.from_numpy(det[:, :5]).float(),
                        torch.from_numpy(gt).float()
                    ).cpu().numpy()
                )

        for thr in iou_thrs:
            tps, fps = [], []
            num_gts = sum(len(gt) for gt in cls_gts)

            for det, gt, ious in zip(cls_dets, cls_gts, ious_per_img):
                if len(det) == 0:
                    continue
                if ious is None:
                    tp = np.zeros(len(det))
                    fp = np.ones(len(det))
                else:
                    tp, fp = compute_tp_fp(det, gt, ious, thr)
                tps.append(tp)
                fps.append(fp)

            if len(tps) == 0:
                class_results[thr].append(
                    dict(num_gts=num_gts, num_dets=0,
                         recall=np.array([]), precision=np.array([]), ap=0.0)
                )
                continue

            tp = np.concatenate(tps)
            fp = np.concatenate(fps)
            order = np.argsort(-np.concatenate([d[:, -1] for d in cls_dets if len(d)]))
            tp, fp = tp[order], fp[order]

            tp = np.cumsum(tp)
            fp = np.cumsum(fp)
            eps = np.finfo(np.float32).eps
            recall = tp / max(num_gts, eps)
            precision = tp / np.maximum(tp + fp, eps)
            ap = average_precision(recall, precision, mode='area')

            class_results[thr].append(
                dict(num_gts=num_gts, num_dets=len(tp),
                     recall=recall, precision=precision, ap=ap)
            )

    return class_results


@METRICS.register_module()
class RotatedCocoMetric(BaseMetric):
    default_prefix = 'coco'

    def __init__(self, iou_thrs=None, collect_device='cpu', prefix=None, **kwargs):
        super().__init__(collect_device=collect_device, prefix=prefix)
        self.iou_thrs = np.linspace(0.5, 0.95, 10) if iou_thrs is None else list(iou_thrs)

    def process(self, data_batch, data_samples):
        for sample in data_samples:
            pred = sample['pred_instances']
            gt = sample['gt_instances']
            self.results.append(dict(
                pred_bboxes=pred['bboxes'].cpu().numpy(),
                pred_scores=pred['scores'].cpu().numpy(),
                pred_labels=pred['labels'].cpu().numpy(),
                gt_bboxes=gt['bboxes'].cpu().numpy(),
                gt_labels=gt['labels'].cpu().numpy()
            ))

    def compute_metrics(self, results):
        logger = MMLogger.get_current_instance()
        class_names = self.dataset_meta['classes']
        num_classes = len(class_names)

        det_results, annotations = [], []
        for r in results:
            per_img = [[] for _ in range(num_classes)]
            for b, s, l in zip(r['pred_bboxes'], r['pred_scores'], r['pred_labels']):
                per_img[l].append(np.concatenate([b, [s]]))
            per_img = [np.vstack(x).astype(np.float32) if len(x) else np.zeros((0,6),np.float32) for x in per_img]
            det_results.append(per_img)
            annotations.append(dict(
                bboxes=r['gt_bboxes'].astype(np.float32),
                labels=r['gt_labels'].astype(np.int64)
            ))

        cls_results = eval_rbbox_map_fast(det_results, annotations, self.iou_thrs)

        table = [['class', 'gts', 'dets', 'mAP', 'AP50', 'AP75']]
        overall_map, overall_50, overall_75 = [], [], []

        for i, name in enumerate(class_names):
            aps = [cls_results[t][i]['ap'] for t in self.iou_thrs]
            mAP = np.mean(aps)
            ap50 = cls_results[0.5][i]['ap'] if 0.5 in cls_results else 0.0
            ap75 = cls_results[0.75][i]['ap'] if 0.75 in cls_results else 0.0
            gts = cls_results[self.iou_thrs[0]][i]['num_gts']
            dets = cls_results[self.iou_thrs[0]][i]['num_dets']

            overall_map.append(mAP)
            overall_50.append(ap50)
            overall_75.append(ap75)

            table.append([name, gts, dets,
                          f'{mAP:.3f}', f'{ap50:.3f}', f'{ap75:.3f}'])

        table.append([
            'Overall', '', '',
            f'{np.mean(overall_map):.3f}',
            f'{np.mean(overall_50):.3f}',
            f'{np.mean(overall_75):.3f}'
        ])

        # Print table
        table_ = AsciiTable(table)
        table_.inner_footing_row_border = True
        print_log('\n' + table_.table, logger=logger)

        return dict(
            bbox_mAP=np.mean(overall_map),
            bbox_mAP50=np.mean(overall_50),
            bbox_mAP75=np.mean(overall_75),
        )
