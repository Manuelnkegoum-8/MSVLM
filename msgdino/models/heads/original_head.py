import copy
import math
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
from mmcv.cnn import Linear
from mmengine.model import constant_init
from mmengine.structures import InstanceData
from torch import Tensor
from mmdet.models.losses import QualityFocalLoss
from mmdet.registry import MODELS
from mmdet.structures import SampleList
from mmdet.structures.bbox import bbox_cxcywh_to_xyxy, bbox_xyxy_to_cxcywh
from mmdet.utils import InstanceList, reduce_mean
from mmdet.models.layers import inverse_sigmoid
from mmdet.models.dense_heads.atss_vlfusion_head import convert_grounding_to_cls_scores
from mmdet.models.dense_heads.dino_head import DINOHead
from .utils import bbox_overlaps
from mmdet.models.utils import multi_apply
from mmcv.ops import batched_nms
from mmdet.models.dense_heads.grounding_dino_head import GroundingDINOHead

@MODELS.register_module()
class VanillaGroundingDINOHead(GroundingDINOHead):
    def __init__(self, pseudo_labelling=False, **kwargs):
        super().__init__(**kwargs)
        self.pseudo_labelling = pseudo_labelling


    def loss(self, hidden_states: Tensor, references: List[Tensor],
             memory_text: Tensor, text_token_mask: Tensor,
             enc_outputs_class: Tensor, enc_outputs_coord: Tensor,
             batch_data_samples: SampleList, dn_meta: Dict[str, int], **kwargs) -> dict:
        """Perform forward propagation and loss calculation of the detection
        head on the queries of the upstream network.

        Args:
            hidden_states (Tensor): Hidden states output from each decoder
                layer, has shape (num_decoder_layers, bs, num_queries_total,
                dim), where `num_queries_total` is the sum of
                `num_denoising_queries` and `num_matching_queries` when
                `self.training` is `True`, else `num_matching_queries`.
            references (list[Tensor]): List of the reference from the decoder.
                The first reference is the `init_reference` (initial) and the
                other num_decoder_layers(6) references are `inter_references`
                (intermediate). The `init_reference` has shape (bs,
                num_queries_total, 4) and each `inter_reference` has shape
                (bs, num_queries, 4) with the last dimension arranged as
                (cx, cy, w, h).
            memory_text (Tensor): Memory text. It has shape (bs, len_text,
                text_embed_dims).
            enc_outputs_class (Tensor): The score of each point on encode
                feature map, has shape (bs, num_feat_points, cls_out_channels).
            enc_outputs_coord (Tensor): The proposal generate from the
                encode feature map, has shape (bs, num_feat_points, 4) with the
                last dimension arranged as (cx, cy, w, h).
            batch_data_samples (list[:obj:`DetDataSample`]): The Data
                Samples. It usually includes information such as
                `gt_instance`, `gt_panoptic_seg` and `gt_sem_seg`.
            dn_meta (Dict[str, int]): The dictionary saves information about
              group collation, including 'num_denoising_queries' and
              'num_denoising_groups'. It will be used for split outputs of
              denoising and matching parts and loss calculation.

        Returns:
            dict: A dictionary of loss components.
        """
        batch_gt_instances = []
        batch_img_metas = []
        for data_sample in batch_data_samples:
            batch_img_metas.append(data_sample.metainfo)
            batch_gt_instances.append(data_sample.gt_instances)

        outs = self(hidden_states, references, memory_text, text_token_mask)
        self.text_masks = text_token_mask

        if self.training and self.pseudo_labelling:
            cls_scores = outs[0][-1] # get the cls scores from the last layer
            bbox_preds = outs[1][-1]
            with torch.no_grad():
                # optionally add pseudo labels for missing annotations
                batch_gt_instances = self._add_pseudo_labels(
                            cls_scores, bbox_preds, batch_gt_instances,
                            batch_img_metas)
           
        loss_inputs = outs + (enc_outputs_class, enc_outputs_coord,
                              batch_gt_instances, batch_img_metas, dn_meta)
        losses = self.loss_by_feat(*loss_inputs)
        return losses

    def _add_pseudo_labels(self, cls_scores:Tensor, 
                           bbox_preds: Tensor, batch_gt_instances: InstanceList,
                             batch_img_metas: List[dict]) -> InstanceList:
        
        """ since in few shot setting some zones may not be annotated due to the construction of the dataset,
        we add pseudo labels for those zones with high confidence predictions."""
        new_batch_gt_instances = []
        score_thresh = 0.3
        for i, (cls_score, bbox_pred, gt_instances, img_meta) in enumerate(
            zip(cls_scores, bbox_preds, batch_gt_instances, batch_img_metas)):
            scores = cls_score.sigmoid() # [num_queries, max_len_text]
            token_positive_maps = gt_instances.token_positive_map[0]
            if token_positive_maps is not None:
                cls_score = convert_grounding_to_cls_scores(
                    logits=cls_score.sigmoid()[None],
                    positive_maps=[token_positive_maps])[0]
                scores, indexes = cls_score.view(-1).topk(50)
                num_classes = cls_score.shape[-1]
                det_labels = indexes % num_classes
                bbox_index = indexes // num_classes
                bbox_pred = bbox_pred[bbox_index]
            else:
                cls_score = cls_score.sigmoid()
                scores, _ = cls_score.max(-1)
                scores, indexes = scores.topk(100)
                bbox_pred = bbox_pred[indexes]
                det_labels = scores.new_zeros(scores.shape, dtype=torch.long)

            bbox_pred = bbox_cxcywh_to_xyxy(bbox_pred) # [num_queries, 4]
            img_h, img_w = img_meta['img_shape']
            factor = bbox_pred.new_tensor([img_w, img_h, img_w,
                                       img_h]).unsqueeze(0)
            bbox_pred = bbox_pred * factor  # [100,4]
            # nms
            nms_cfg = dict(type='nms', iou_threshold=0.5)
            det_, item_indices = batched_nms(bbox_pred.float(), scores.float(), det_labels, nms_cfg)
            bbox_pred = bbox_pred[item_indices]
            scores = det_[:,-1]
            det_labels = det_labels[item_indices]

            thresh = max(scores.mean().item() + scores.std().item(), 0.35)
            mask = scores >= thresh
            scores = scores[mask]
            bbox_pred = bbox_pred[mask]
            det_labels = det_labels[mask]
            # now we have scores and bbox_pred for top 100 predictions we can add pseudo labels
            add_instances = InstanceData()
            selected_bboxes = []
            selected_labels = []
            pos_maps = []
            for bbox, label in zip(bbox_pred, det_labels):
                # filter out boxes that have high iou with existing gt boxes
                if len(gt_instances.bboxes) == 0:
                    iou = torch.tensor([0.0], device=bbox.device)
                else:
                    iou = bbox_overlaps(bbox.unsqueeze(0),
                                        gt_instances.bboxes)  # [1, num_gt]
                if iou.max() < 0.3:
                    selected_bboxes.append(bbox.unsqueeze(0))
                    selected_labels.append(label.unsqueeze(0))
                    map_pos = torch.zeros(self.max_text_len, device=bbox.device)
                    for j in token_positive_maps[label.item() + 1]:
                        map_pos[j] = 1.0
                    pos_maps.append(map_pos.unsqueeze(0))

            if len(selected_bboxes) > 0:
                print(f'Image {i}: added {len(selected_bboxes)} pseudo labels with thresh {thresh:.2f}')
                bboxes = torch.cat(selected_bboxes, dim=0)
                labels = torch.cat(selected_labels, dim=0)
                pos_maps = torch.cat(pos_maps, dim=0)
                add_instances.positive_maps = torch.cat(
                    [gt_instances.positive_maps, pos_maps], dim=0)
                add_instances.bboxes = torch.cat(
                    [gt_instances.bboxes, bboxes], dim=0)
                add_instances.labels = torch.cat(
                    [gt_instances.labels, labels], dim=0)
                add_instances.text_token_mask = gt_instances.text_token_mask[0].repeat(
                    add_instances.bboxes.shape[0], 1)
            else:
                add_instances = gt_instances
            new_batch_gt_instances.append(add_instances)
        return new_batch_gt_instances
    
    @staticmethod
    def split_outputs(all_layers_cls_scores: Tensor,
                      all_layers_bbox_preds: Tensor,
                      dn_meta: Dict[str, int]) -> Tuple[Tensor]:
        """Split outputs of the denoising part and the matching part.

        For the total outputs of `num_queries_total` length, the former
        `num_denoising_queries` outputs are from denoising queries, and
        the rest `num_matching_queries` ones are from matching queries,
        where `num_queries_total` is the sum of `num_denoising_queries` and
        `num_matching_queries`.

        Args:
            all_layers_cls_scores (Tensor): Classification scores of all
                decoder layers, has shape (num_decoder_layers, bs,
                num_queries_total, cls_out_channels).
            all_layers_bbox_preds (Tensor): Regression outputs of all decoder
                layers. Each is a 4D-tensor with normalized coordinate format
                (cx, cy, w, h) and has shape (num_decoder_layers, bs,
                num_queries_total, 4).
            dn_meta (Dict[str, int]): The dictionary saves information about
              group collation, including 'num_denoising_queries' and
              'num_denoising_groups'.

        Returns:
            Tuple[Tensor]: a tuple containing the following outputs.

            - all_layers_matching_cls_scores (Tensor): Classification scores
              of all decoder layers in matching part, has shape
              (num_decoder_layers, bs, num_matching_queries, cls_out_channels).
            - all_layers_matching_bbox_preds (Tensor): Regression outputs of
              all decoder layers in matching part. Each is a 4D-tensor with
              normalized coordinate format (cx, cy, w, h) and has shape
              (num_decoder_layers, bs, num_matching_queries, 4).
            - all_layers_denoising_cls_scores (Tensor): Classification scores
              of all decoder layers in denoising part, has shape
              (num_decoder_layers, bs, num_denoising_queries,
              cls_out_channels).
            - all_layers_denoising_bbox_preds (Tensor): Regression outputs of
              all decoder layers in denoising part. Each is a 4D-tensor with
              normalized coordinate format (cx, cy, w, h) and has shape
              (num_decoder_layers, bs, num_denoising_queries, 4).
        """
        
        if dn_meta is not None:
            num_denoising_queries = dn_meta['num_denoising_queries']
            all_layers_denoising_cls_scores = \
                all_layers_cls_scores[:, :, : num_denoising_queries, :]
            all_layers_denoising_bbox_preds = \
                all_layers_bbox_preds[:, :, : num_denoising_queries, :]
            all_layers_matching_cls_scores = \
                all_layers_cls_scores[:, :, num_denoising_queries:, :]
            all_layers_matching_bbox_preds = \
                all_layers_bbox_preds[:, :, num_denoising_queries:, :]
        else:
            all_layers_denoising_cls_scores = None
            all_layers_denoising_bbox_preds = None
            all_layers_matching_cls_scores = all_layers_cls_scores
            all_layers_matching_bbox_preds = all_layers_bbox_preds
        return (all_layers_matching_cls_scores, all_layers_matching_bbox_preds,
                all_layers_denoising_cls_scores,
                all_layers_denoising_bbox_preds)
    



@MODELS.register_module()
class VanillaDINOHead(DINOHead):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
    
    @staticmethod
    def split_outputs(all_layers_cls_scores: Tensor,
                      all_layers_bbox_preds: Tensor,
                      dn_meta: Dict[str, int]) -> Tuple[Tensor]:
        """Split outputs of the denoising part and the matching part.

        For the total outputs of `num_queries_total` length, the former
        `num_denoising_queries` outputs are from denoising queries, and
        the rest `num_matching_queries` ones are from matching queries,
        where `num_queries_total` is the sum of `num_denoising_queries` and
        `num_matching_queries`.

        Args:
            all_layers_cls_scores (Tensor): Classification scores of all
                decoder layers, has shape (num_decoder_layers, bs,
                num_queries_total, cls_out_channels).
            all_layers_bbox_preds (Tensor): Regression outputs of all decoder
                layers. Each is a 4D-tensor with normalized coordinate format
                (cx, cy, w, h) and has shape (num_decoder_layers, bs,
                num_queries_total, 4).
            dn_meta (Dict[str, int]): The dictionary saves information about
              group collation, including 'num_denoising_queries' and
              'num_denoising_groups'.

        Returns:
            Tuple[Tensor]: a tuple containing the following outputs.

            - all_layers_matching_cls_scores (Tensor): Classification scores
              of all decoder layers in matching part, has shape
              (num_decoder_layers, bs, num_matching_queries, cls_out_channels).
            - all_layers_matching_bbox_preds (Tensor): Regression outputs of
              all decoder layers in matching part. Each is a 4D-tensor with
              normalized coordinate format (cx, cy, w, h) and has shape
              (num_decoder_layers, bs, num_matching_queries, 4).
            - all_layers_denoising_cls_scores (Tensor): Classification scores
              of all decoder layers in denoising part, has shape
              (num_decoder_layers, bs, num_denoising_queries,
              cls_out_channels).
            - all_layers_denoising_bbox_preds (Tensor): Regression outputs of
              all decoder layers in denoising part. Each is a 4D-tensor with
              normalized coordinate format (cx, cy, w, h) and has shape
              (num_decoder_layers, bs, num_denoising_queries, 4).
        """
        
        if dn_meta is not None:
            num_denoising_queries = dn_meta['num_denoising_queries']
            all_layers_denoising_cls_scores = \
                all_layers_cls_scores[:, :, : num_denoising_queries, :]
            all_layers_denoising_bbox_preds = \
                all_layers_bbox_preds[:, :, : num_denoising_queries, :]
            all_layers_matching_cls_scores = \
                all_layers_cls_scores[:, :, num_denoising_queries:, :]
            all_layers_matching_bbox_preds = \
                all_layers_bbox_preds[:, :, num_denoising_queries:, :]
        else:
            all_layers_denoising_cls_scores = None
            all_layers_denoising_bbox_preds = None
            all_layers_matching_cls_scores = all_layers_cls_scores
            all_layers_matching_bbox_preds = all_layers_bbox_preds
        return (all_layers_matching_cls_scores, all_layers_matching_bbox_preds,
                all_layers_denoising_cls_scores,
                all_layers_denoising_bbox_preds)