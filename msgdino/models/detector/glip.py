# Copyright (c) OpenMMLab. All rights reserved.
import copy
import re
import warnings
from typing import Optional, Tuple, Union
import torch
from torch import Tensor
from mmengine.runner.checkpoint import CheckpointLoader
from mmengine.logging import MMLogger

from mmdet.registry import MODELS
from mmdet.structures import SampleList
from mmdet.utils import ConfigType, OptConfigType, OptMultiConfig
from mmdet.models.detectors.single_stage import SingleStageDetector
from mmdet.models.detectors.glip import *
from mmdet.models.dense_heads.atss_vlfusion_head import *


__all__ = ['VanillaGLIP', 'MSGLIP']

@MODELS.register_module()
class VanillaGLIP(GLIP):
    """Implementation of `GLIP <https://arxiv.org/abs/2112.03857>`_
    Args:
        backbone (:obj:`ConfigDict` or dict): The backbone config.
        neck (:obj:`ConfigDict` or dict): The neck config.
        bbox_head (:obj:`ConfigDict` or dict): The bbox head config.
        language_model (:obj:`ConfigDict` or dict): The language model config.
        train_cfg (:obj:`ConfigDict` or dict, optional): The training config
            of GLIP. Defaults to None.
        test_cfg (:obj:`ConfigDict` or dict, optional): The testing config
            of GLIP. Defaults to None.
        data_preprocessor (:obj:`ConfigDict` or dict, optional): Config of
            :class:`DetDataPreprocessor` to process the input data.
            Defaults to None.
        init_cfg (:obj:`ConfigDict` or list[:obj:`ConfigDict`] or dict or
            list[dict], optional): Initialization config dict.
            Defaults to None.
    """
    def __init__(self, modality: str= 'ir', *args, **kwargs):
        assert modality in ['rgb', 'ir']
        self.modality = modality
        super().__init__(*args, **kwargs)
    

    def extract_feat(self, batch_inputs) -> Tensor:
        if self.modality == 'rgb':
            x = batch_inputs[0]
        else:
            x = batch_inputs[1]
        x = self.backbone(x)
        if self.with_neck:
            x = self.neck(x)
        return x
    def loss(self, batch_inputs: Tensor,
             batch_data_samples: SampleList) -> Union[dict, list]:
        # TODO: Only open vocabulary tasks are supported for training now.
        text_prompts = [
            data_samples.text for data_samples in batch_data_samples
        ]
        gt_labels = [
            data_samples.gt_instances.labels
            for data_samples in batch_data_samples
        ]

        new_text_prompts = []
        positive_maps = []
        if len(set(text_prompts)) == 1:
            # All the text prompts are the same,
            # so there is no need to calculate them multiple times.
            tokenized, caption_string, tokens_positive, _ = \
                self.get_tokens_and_prompts(
                    text_prompts[0], True)
            new_text_prompts = [caption_string] * len(batch_inputs[0])
            for gt_label in gt_labels:
                new_tokens_positive = [
                    tokens_positive[label] for label in gt_label
                ]
                _, positive_map = self.get_positive_map(
                    tokenized, new_tokens_positive)
                positive_maps.append(positive_map)
        else:
            for text_prompt, gt_label in zip(text_prompts, gt_labels):
                tokenized, caption_string, tokens_positive, _ = \
                    self.get_tokens_and_prompts(
                        text_prompt, True)
                new_tokens_positive = [
                    tokens_positive[label] for label in gt_label
                ]
                _, positive_map = self.get_positive_map(
                    tokenized, new_tokens_positive)
                positive_maps.append(positive_map)
                new_text_prompts.append(caption_string)

        language_dict_features = self.language_model(new_text_prompts)
        for i, data_samples in enumerate(batch_data_samples):
            # .bool().float() is very important
            positive_map = positive_maps[i].to(
                batch_inputs[0].device).bool().float()
            data_samples.gt_instances.positive_maps = positive_map

        visual_features = self.extract_feat(batch_inputs)

        losses = self.bbox_head.loss(visual_features, language_dict_features,
                                     batch_data_samples)
        return losses


    def predict(self,
                batch_inputs: Tensor,
                batch_data_samples: SampleList,
                rescale: bool = True) -> SampleList:
        """Predict results from a batch of inputs and data samples with post-
        processing.

        Args:
            batch_inputs (Tensor): Inputs with shape (N, C, H, W).
            batch_data_samples (List[:obj:`DetDataSample`]): The Data
                Samples. It usually includes information such as
                `gt_instance`, `gt_panoptic_seg` and `gt_sem_seg`.
            rescale (bool): Whether to rescale the results.
                Defaults to True.

        Returns:
            list[:obj:`DetDataSample`]: Detection results of the
            input images. Each DetDataSample usually contain
            'pred_instances'. And the ``pred_instances`` usually
            contains following keys.

                - scores (Tensor): Classification scores, has a shape
                    (num_instance, )
                - labels (Tensor): Labels of bboxes, has a shape
                    (num_instances, ).
                - label_names (List[str]): Label names of bboxes.
                - bboxes (Tensor): Has a shape (num_instances, 4),
                    the last dimension 4 arrange as (x1, y1, x2, y2).
        """
        text_prompts = []
        enhanced_text_prompts = []
        tokens_positives = []
        for data_samples in batch_data_samples:
            text_prompts.append(data_samples.text)
            if 'caption_prompt' in data_samples:
                enhanced_text_prompts.append(data_samples.caption_prompt)
            else:
                enhanced_text_prompts.append(None)
            tokens_positives.append(data_samples.get('tokens_positive', None))

        if 'custom_entities' in batch_data_samples[0]:
            # Assuming that the `custom_entities` flag
            # inside a batch is always the same. For single image inference
            custom_entities = batch_data_samples[0].custom_entities
        else:
            custom_entities = False

        if len(set(text_prompts)) == 1:
            # All the text prompts are the same,
            # so there is no need to calculate them multiple times.
            _positive_maps_and_prompts = [
                self.get_tokens_positive_and_prompts(
                    text_prompts[0], custom_entities, enhanced_text_prompts[0],
                    tokens_positives[0])
            ] * len(batch_inputs[0])
        else:
            _positive_maps_and_prompts = [
                self.get_tokens_positive_and_prompts(text_prompt,
                                                     custom_entities,
                                                     enhanced_text_prompt,
                                                     tokens_positive)
                for text_prompt, enhanced_text_prompt, tokens_positive in zip(
                    text_prompts, enhanced_text_prompts, tokens_positives)
            ]

        token_positive_maps, text_prompts, _, entities = zip(
            *_positive_maps_and_prompts)

        visual_features = self.extract_feat(batch_inputs)

        if isinstance(text_prompts[0], list):
            # chunked text prompts, only bs=1 is supported
            assert len(batch_inputs[0]) == 1
            count = 0
            results_list = []

            entities = [[item for lst in entities[0] for item in lst]]

            for b in range(len(text_prompts[0])):
                text_prompts_once = [text_prompts[0][b]]
                token_positive_maps_once = token_positive_maps[0][b]
                language_dict_features = self.language_model(text_prompts_once)
                batch_data_samples[
                    0].token_positive_map = token_positive_maps_once

                pred_instances = self.bbox_head.predict(
                    copy.deepcopy(visual_features),
                    language_dict_features,
                    batch_data_samples,
                    rescale=rescale)[0]

                if len(pred_instances) > 0:
                    pred_instances.labels += count
                count += len(token_positive_maps_once)
                results_list.append(pred_instances)
            results_list = [results_list[0].cat(results_list)]
        else:
            language_dict_features = self.language_model(list(text_prompts))

            for i, data_samples in enumerate(batch_data_samples):
                data_samples.token_positive_map = token_positive_maps[i]

            results_list = self.bbox_head.predict(
                visual_features,
                language_dict_features,
                batch_data_samples,
                rescale=rescale)

        for data_sample, pred_instances, entity in zip(batch_data_samples,
                                                       results_list, entities):
            if len(pred_instances) > 0:
                label_names = []
                for labels in pred_instances.labels:
                    if labels >= len(entity):
                        warnings.warn(
                            'The unexpected output indicates an issue with '
                            'named entity recognition. You can try '
                            'setting custom_entities=True and running '
                            'again to see if it helps.')
                        label_names.append('unobject')
                    else:
                        label_names.append(entity[labels])
                # for visualization
                pred_instances.label_names = label_names
            data_sample.pred_instances = pred_instances
        return batch_data_samples

@MODELS.register_module()
class MSGLIP(VanillaGLIP):
    def __init__(self, fusion_cfg, *args, **kwargs):
        self.fusion_cfg = fusion_cfg
        self.model_name = '/lustre/fswork/projects/rech/ouo/umc19ta/coco_pretrained_weights/bert-base-uncased'
        super().__init__(*args, **kwargs)
        self.neck_ir = copy.deepcopy(self.neck) if self.with_neck else None
        early_fuse = self.bbox_head.head.early_fuse
        use_checkpoint = self.bbox_head.head.use_checkpoint
        num_dyhead_blocks = self.bbox_head.head.num_dyhead_blocks
        lang_model_name = self.model_name
        in_channels = self.bbox_head.in_channels
        feat_channels = self.bbox_head.feat_channels
        num_base_priors = self.bbox_head.num_base_priors
        self.bbox_head.head = MSVLFusionModule(
            fusion_cfg=self.fusion_cfg,
            in_channels=in_channels,
            feat_channels=feat_channels,
            num_base_priors=num_base_priors,
            early_fuse=early_fuse,
            use_checkpoint=use_checkpoint,
            num_dyhead_blocks=num_dyhead_blocks,
            lang_model_name=lang_model_name)


    def init_weights(self) -> None:
        """Initialize weights for Transformer and other components."""
        logger = MMLogger.get_current_instance()
        if self.init_cfg is None:
            logger.warning(f'No pre-trained weights for '
                       f'{self.__class__.__name__}, '
                       f'training start from scratch')
            super().init_weights()
        else:
            assert 'checkpoint' in self.init_cfg, f'Only support ' \
                                                  f'specify `Pretrained` in ' \
                                                  f'`init_cfg` in ' \
                                                  f'{self.__class__.__name__} '
            logger.info(f'load model from: {self.init_cfg.checkpoint}')
            ckpt = CheckpointLoader.load_checkpoint(
                self.init_cfg.checkpoint, logger=logger, map_location='cpu')
            if 'state_dict' in ckpt:
                _state_dict = ckpt['state_dict']
            elif 'model' in ckpt:
                _state_dict = ckpt['model']
            else:
                _state_dict = ckpt
            
            new_state_dict = self.state_dict()
            for k in _state_dict:
                if k not in new_state_dict:
                    logger.warning(f"{k} is not in the model skipping")
                    continue
                elif 'neck' in k:
                    logger.info(f"Duplicating {k} to {k.replace('neck.', 'neck_ir.')}")
                    ir_k = k.replace('neck.', 'neck_ir.')
                    new_state_dict[k] = _state_dict[k].clone()
                    new_state_dict[ir_k] = _state_dict[k].clone()
                elif k.startswith('bbox_head.head.dyhead_tower'):
                    logger.info(f"Duplicating {k} to {k.replace('bbox_head.head.dyhead_tower', 'bbox_head.head.dyhead_tower_ir')}")
                    ir_k = k.replace('bbox_head.head.dyhead_tower', 'bbox_head.head.dyhead_tower_ir')
                    new_state_dict[ir_k] = _state_dict[k].clone()
                    new_state_dict[k] = _state_dict[k].clone()
                else:
                    logger.info(f"Loading {k}")
                    new_state_dict[k] = _state_dict[k].clone()

            # load state_dict
            self.load_state_dict(new_state_dict, strict=True)


    def extract_feat(self, batch_inputs) -> Tensor:
        x_rgb = batch_inputs[0]
        x_ir = batch_inputs[1]
        x_rgb = self.backbone(x_rgb)
        x_ir = self.backbone_ir(x_ir) if hasattr(self, 'backbone_ir') else self.backbone(x_ir)
        if self.with_neck:
            x_rgb = self.neck(x_rgb)
            x_ir = self.neck_ir(x_ir) if hasattr(self, 'neck_ir') else self.neck(x_ir)
        return (x_rgb, x_ir)
    



class MSVLFusionModule(VLFusionModule):
    """Visual-lang Fusion Module."""

    def __init__(self, fusion_cfg, *args, **kwargs) -> None:
        self.fusion_cfg = fusion_cfg
        super().__init__(**kwargs)
        self.fusion_block = MODELS.build(self.fusion_cfg)
        self.add_module('dyhead_tower_ir', copy.deepcopy(self.dyhead_tower))


    

    def forward(self, visual_feats: Tuple[Tensor],
                language_feats: dict) -> Tuple:
        feat_inputs = {'visual': visual_feats[0], 'lang': copy.deepcopy(language_feats)}
        feat_inputs_ir = {'visual': visual_feats[1], 'lang': copy.deepcopy(language_feats)}
        dyhead_tower_vis = self.dyhead_tower(feat_inputs)
        dyhead_tower_ir = self.dyhead_tower_ir(feat_inputs_ir)

        if self.early_fuse:
            embedding = dyhead_tower_vis['lang']['hidden']
            embedding_ir = dyhead_tower_ir['lang']['hidden']
        else:
            embedding = language_feats['embedded']
            embedding_ir = language_feats['embedded']


        text_feats = torch.stack((embedding, embedding_ir), dim=2) 
        
        embedding = F.normalize(embedding, p=2, dim=-1)
        embedding_ir = F.normalize(embedding_ir, p=2, dim=-1)
        dot_product_proj_tokens = self.dot_product_projection_text(embedding /
                                                                   2.0)
        dot_product_proj_tokens_ir = self.dot_product_projection_text(embedding_ir / 2.0)

        dot_product_proj_tokens_bias = torch.matmul(
            embedding, self.bias_lang) + self.bias0
        dot_product_proj_tokens_bias_ir = torch.matmul(
            embedding_ir, self.bias_lang) + self.bias0

        bbox_preds = []
        centerness = []
        cls_logits = []
        

        # fuse visual features from rgb and ir
        
        fused_feats = self.fusion_block.forward(dyhead_tower_vis['visual'],
                                                 dyhead_tower_ir['visual'],
                                                 text_feats=text_feats)
        for i, feature in enumerate(fused_feats):
            visual = feature
            B, C, H, W = visual.shape

            bbox_pred = self.scales[i](self.bbox_pred(visual))
            bbox_preds.append(bbox_pred)
            centerness.append(self.centerness(visual))

            dot_product_proj_queries = permute_and_flatten(
                visual, B, self.num_base_priors, C, H, W)

            bias = dot_product_proj_tokens_bias.unsqueeze(1).repeat(
                1, self.num_base_priors, 1)
            bias_ir = dot_product_proj_tokens_bias_ir.unsqueeze(1).repeat(
                1, self.num_base_priors, 1)
            

            dot_product_logit_vis = (
                torch.matmul(dot_product_proj_queries,
                             dot_product_proj_tokens.transpose(-1, -2)) /
                self.log_scale.exp()) + bias
            
            dot_product_logit_ir = (
                torch.matmul(dot_product_proj_queries,
                             dot_product_proj_tokens_ir.transpose(-1, -2)) /
                self.log_scale.exp()) + bias_ir



            dot_product_logit = torch.stack((dot_product_logit_vis, dot_product_logit_ir), dim=2)
            dot_product_logit = dot_product_logit.max(dim=2)[0]  # take the max of the two modalities

            dot_product_logit = torch.clamp(
                dot_product_logit, max=MAX_CLAMP_VALUE)
            dot_product_logit = torch.clamp(
                dot_product_logit, min=-MAX_CLAMP_VALUE)
            cls_logits.append(dot_product_logit)

        return bbox_preds, centerness, cls_logits
