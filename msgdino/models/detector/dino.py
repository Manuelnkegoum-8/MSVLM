# Copyright (c) OpenMMLab. All rights reserved.
import copy
import warnings
import torch.nn.functional as F
from typing import Dict, Optional, Tuple, Union
import torch
import torch.nn as nn
from mmengine.runner.amp import autocast
from torch import Tensor
from mmdet.registry import MODELS
from mmdet.models.detectors.grounding_dino import *
from mmengine.runner.checkpoint import CheckpointLoader
from mmengine.logging import MMLogger

__all__ = ['VanillaGroundingDINO', 'MSGroundingDINO']


@MODELS.register_module()
class VanillaGroundingDINO(GroundingDINO):
    """Implementation of `Grounding DINO: Marrying DINO with Grounded Pre-
    Training for Open-Set Object Detection.

    <https://arxiv.org/abs/2303.05499>`_

    Code is modified from the `official github repo
    <https://github.com/IDEA-Research/GroundingDINO>`_.
    """

    def __init__(self, modality='rgb', *args, **kwargs) -> None:
        self.modality = modality
        super().__init__(*args, **kwargs)
    
    def extract_feat(self, batch_inputs: Tensor) -> Tuple[Tensor]:
        """Extract features.

        Args:
            batch_inputs (Tensor): Image tensor, has shape (bs, dim, H, W).

        Returns:
            tuple[Tensor]: Tuple of feature maps from neck. Each feature map
            has shape (bs, dim, H, W).
        """
        inpt = batch_inputs[0] if self.modality == 'rgb' else batch_inputs[1]
        x = self.backbone(inpt)
        if self.with_neck:
            x = self.neck(x)
        return x
    

@MODELS.register_module()
class MSGroundingDINO(VanillaGroundingDINO):
    def __init__(self,
                 fusion_cfg,
                use_autocast=True,
                save_embeddings=False,
                use_dn=False,
                *args, **kwargs) -> None:
        self.fusion_cfg = fusion_cfg
        self.save_embeddings = save_embeddings
        self.use_autocast = use_autocast
        self.use_dn = use_dn
        super().__init__(*args, **kwargs)
        self.encoder_ir = copy.deepcopy(self.encoder)
        self.neck_ir = copy.deepcopy(self.neck)
        self.fusion_block = MODELS.build(self.fusion_cfg)


    def init_weights(self) -> None:
        """Initialize weights for Transformer and other components."""
        logger = MMLogger.get_current_instance()
        if self.init_cfg is None:
            logger.warning(f'No pre-trained weights for '
                       f'{self.__class__.__name__}, '
                       f'training start from scratch')
            super().init_weights()
            nn.init.constant_(self.text_feat_map.bias.data, 0)
            nn.init.xavier_uniform_(self.text_feat_map.weight.data)
            # init encoder_ir the same as encoder
            self.encoder_ir.load_state_dict(self.encoder.state_dict())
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
                if k.startswith('encoder'):
                    ir_k = k.replace('encoder.', 'encoder_ir.')
                    new_state_dict[k] = _state_dict[k].clone()
                    new_state_dict[ir_k] = _state_dict[k].clone()
                elif 'neck' in k:
                    ir_k = k.replace('neck.', 'neck_ir.')
                    new_state_dict[k] = _state_dict[k].clone()
                    new_state_dict[ir_k] = _state_dict[k].clone()
                elif k.startswith('decoder'):
                    if _state_dict[k].shape == new_state_dict[k].shape:
                        new_state_dict[k] = _state_dict[k].clone()
                    else:
                        logger.warning(f"Shape mismatch for {k} ")
                        value = _state_dict[k].clone()
                        new_state_dict[k] = value.repeat(2, 1) if value.ndim == 2 else value.repeat(2)
                else:
                    new_state_dict[k] = _state_dict[k].clone()

            # load state_dict
            self.load_state_dict(new_state_dict, strict=True)
    
    def pre_transformer(
            self,
            mlvl_feats_rgb: Tuple[Tensor],
            mlvl_feats_ir: Tuple[Tensor],
            batch_data_samples: OptSampleList = None) -> Tuple[Dict]:

        feat_flatten_rgb, mask_flatten_rgb, lvl_pos_embed_flatten_rgb, \
            spatial_shapes_rgb,  valid_ratios_rgb = \
            self.project_data(mlvl_feats_rgb, batch_data_samples)
        feat_flatten_ir, mask_flatten_ir, lvl_pos_embed_flatten_ir, \
            spatial_shapes_ir,  valid_ratios_ir = \
            self.project_data(mlvl_feats_ir, batch_data_samples)
        
        level_start_index_rgb = torch.cat((
            spatial_shapes_rgb.new_zeros((1, )),  # (num_level)
            spatial_shapes_rgb.prod(1).cumsum(0)[:-1]))
        level_start_index_ir = torch.cat((
            spatial_shapes_ir.new_zeros((1, )),  # (num_level)
            spatial_shapes_ir.prod(1).cumsum(0)[:-1]))
        
        spatial_shapes = torch.cat([spatial_shapes_rgb, spatial_shapes_ir], dim=0)
        level_start_index_common = torch.cat((
            spatial_shapes.new_zeros((1, )),  # (num_level)
            spatial_shapes.prod(1).cumsum(0)[:-1]))
        
        
        encoder_inputs_dict_rgb = dict(
            feat=feat_flatten_rgb,
            feat_mask=mask_flatten_rgb,
            feat_pos=lvl_pos_embed_flatten_rgb,
            spatial_shapes=spatial_shapes_rgb,
            level_start_index=level_start_index_rgb,
            valid_ratios=valid_ratios_rgb)
        
        encoder_inputs_dict_ir = dict(
            feat=feat_flatten_ir,
            feat_mask=mask_flatten_ir,
            feat_pos=lvl_pos_embed_flatten_ir,
            spatial_shapes=spatial_shapes_ir,
            level_start_index=level_start_index_ir,
            valid_ratios=valid_ratios_ir)
        
        decoder_inputs_dict = dict(
                memory_mask = mask_flatten_rgb | mask_flatten_ir if mask_flatten_rgb is not None else None,
                spatial_shapes = spatial_shapes_rgb,
                level_start_index = level_start_index_rgb,
                valid_ratios = valid_ratios_rgb,
            )
        return encoder_inputs_dict_rgb, encoder_inputs_dict_ir, decoder_inputs_dict

    def project_data(
            self,
            mlvl_feats: Tuple[Tensor],
            batch_data_samples: OptSampleList = None) -> Tuple[Dict]:
        batch_size = mlvl_feats[0].size(0)

        # construct binary masks for the transformer.
        assert batch_data_samples is not None
        batch_input_shape = batch_data_samples[0].batch_input_shape
        input_img_h, input_img_w = batch_input_shape
        img_shape_list = [sample.img_shape for sample in batch_data_samples]
        same_shape_flag = all([
            s[0] == input_img_h and s[1] == input_img_w for s in img_shape_list
        ])
        # support torch2onnx without feeding masks
        if torch.onnx.is_in_onnx_export() or same_shape_flag:
            mlvl_masks = []
            mlvl_pos_embeds = []
            for feat in mlvl_feats:
                mlvl_masks.append(None)
                mlvl_pos_embeds.append(
                    self.positional_encoding(None, input=feat))
        else:
            masks = mlvl_feats[0].new_ones(
                (batch_size, input_img_h, input_img_w))
            for img_id in range(batch_size):
                img_h, img_w = img_shape_list[img_id]
                masks[img_id, :img_h, :img_w] = 0
            # NOTE following the official DETR repo, non-zero
            # values representing ignored positions, while
            # zero values means valid positions.

            mlvl_masks = []
            mlvl_pos_embeds = []
            for feat in mlvl_feats:
                mlvl_masks.append(
                    F.interpolate(masks[None], size=feat.shape[-2:]).to(
                        torch.bool).squeeze(0))
                mlvl_pos_embeds.append(
                    self.positional_encoding(mlvl_masks[-1]))

        feat_flatten = []
        lvl_pos_embed_flatten = []
        mask_flatten = []
        spatial_shapes = []
        for lvl, (feat, mask, pos_embed) in enumerate(
                zip(mlvl_feats, mlvl_masks, mlvl_pos_embeds)):
            batch_size, c, h, w = feat.shape
            spatial_shape = torch._shape_as_tensor(feat)[2:].to(feat.device)
            # [bs, c, h_lvl, w_lvl] -> [bs, h_lvl*w_lvl, c]
            feat = feat.view(batch_size, c, -1).permute(0, 2, 1)
            pos_embed = pos_embed.view(batch_size, c, -1).permute(0, 2, 1)
            lvl_pos_embed = pos_embed + self.level_embed[lvl].view(1, 1, -1)
            # [bs, h_lvl, w_lvl] -> [bs, h_lvl*w_lvl]
            if mask is not None:
                mask = mask.flatten(1)

            feat_flatten.append(feat)
            lvl_pos_embed_flatten.append(lvl_pos_embed)
            mask_flatten.append(mask)
            spatial_shapes.append(spatial_shape)

        # (bs, num_feat_points, dim)
        feat_flatten = torch.cat(feat_flatten, 1)
        lvl_pos_embed_flatten = torch.cat(lvl_pos_embed_flatten, 1)
        # (bs, num_feat_points), where num_feat_points = sum_lvl(h_lvl*w_lvl)
        if mask_flatten[0] is not None:
            mask_flatten = torch.cat(mask_flatten, 1)
        else:
            mask_flatten = None

        # (num_level, 2)
        spatial_shapes = torch.cat(spatial_shapes).view(-1, 2)
        
        if mlvl_masks[0] is not None:
            valid_ratios = torch.stack(  # (bs, num_level, 2)
                [self.get_valid_ratio(m) for m in mlvl_masks], 1)
        else:
            valid_ratios = mlvl_feats[0].new_ones(batch_size, len(mlvl_feats),
                                                  2)

        return feat_flatten, mask_flatten, lvl_pos_embed_flatten, spatial_shapes, \
         valid_ratios
        



    def forward_transformer(
        self,
        img_feats_rgb: Tuple[Tensor],
        img_feats_ir: Tuple[Tensor],
        text_dict: Dict,
        batch_data_samples: OptSampleList = None,
    ) -> Dict:
        encoder_inputs_dict_rgb, encoder_inputs_dict_ir, decoder_inputs_dict = self.pre_transformer(
            img_feats_rgb, img_feats_ir, batch_data_samples)

        text_dict_ir = {k : v.clone() if isinstance(v, Tensor) else copy.deepcopy(v) for k, v in text_dict.items()}
        text_dict_rgb = {k : v.clone() if isinstance(v, Tensor) else copy.deepcopy(v) for k, v in text_dict.items()}

        encoder_outputs_dict_rgb = self.forward_encoder(
            **encoder_inputs_dict_rgb, text_dict=text_dict_rgb, modality='rgb')

        encoder_outputs_dict_ir = self.forward_encoder(
            **encoder_inputs_dict_ir, text_dict=text_dict_ir, modality='ir')

        keys = copy.deepcopy(list(encoder_outputs_dict_rgb.keys()))
        for key in keys:
            # modify the key of encoder_outputs_dict_rgb to avoid conflict
            encoder_outputs_dict_rgb[key + '_rgb'] = encoder_outputs_dict_rgb.pop(key)
            encoder_outputs_dict_ir[key + '_ir'] = encoder_outputs_dict_ir.pop(key)

        tmp_dec_in, head_inputs_dict = self.pre_decoder(
            **encoder_outputs_dict_rgb, **encoder_outputs_dict_ir, batch_data_samples=batch_data_samples)
        decoder_inputs_dict.update(tmp_dec_in)

        
        decoder_outputs_dict = self.forward_decoder(**decoder_inputs_dict)
        head_inputs_dict.update(decoder_outputs_dict)

        return head_inputs_dict

    def forward_encoder(self, feat: Tensor, feat_mask: Tensor,
                        feat_pos: Tensor, spatial_shapes: Tensor,
                        level_start_index: Tensor, valid_ratios: Tensor,
                        text_dict: Dict, modality: str) -> Dict:
        text_token_mask = text_dict['text_token_mask']
        if modality == 'ir':
            memory, memory_text = self.encoder_ir(
                query=feat,
                query_pos=feat_pos,
                key_padding_mask=feat_mask,  # for self_attn
                spatial_shapes=spatial_shapes,
                level_start_index=level_start_index,
                valid_ratios=valid_ratios,
                # for text encoder
                memory_text=text_dict['embedded'],
                text_attention_mask=~text_token_mask,
                position_ids=text_dict['position_ids'],
                text_self_attention_masks=text_dict['masks'])  
        else:
            memory, memory_text = self.encoder(
                query=feat,
                query_pos=feat_pos,
                key_padding_mask=feat_mask,  # for self_attn
                spatial_shapes=spatial_shapes,
                level_start_index=level_start_index,
                valid_ratios=valid_ratios,
                # for text encoder
                memory_text=text_dict['embedded'],
                text_attention_mask=~text_token_mask,
                position_ids=text_dict['position_ids'],
                text_self_attention_masks=text_dict['masks'])

        encoder_outputs_dict = dict(
                memory=memory,
                memory_mask=feat_mask,
                spatial_shapes=spatial_shapes,
                memory_text=memory_text,
                text_token_mask=text_token_mask)
        return encoder_outputs_dict


    def pre_decoder(
        self,
        memory_rgb: Tensor,
        memory_mask_rgb: Tensor,
        spatial_shapes_rgb: Tensor,
        memory_text_rgb: Tensor,
        text_token_mask_rgb: Tensor,
        memory_ir: Tensor,
        memory_mask_ir: Tensor,
        spatial_shapes_ir: Tensor,
        memory_text_ir: Tensor,
        text_token_mask_ir: Tensor,
        batch_data_samples: OptSampleList = None,
    ) -> Tuple[Dict]:
        bs, _, c = memory_rgb.shape
        output_memory_rgb, output_proposals = self.gen_encoder_output_proposals(
            memory_rgb, memory_mask_rgb, spatial_shapes_rgb)
        output_memory_ir, output_proposals_ir = self.gen_encoder_output_proposals(
            memory_ir, memory_mask_ir, spatial_shapes_ir)

        enc_outputs_class_ir = self.bbox_head.cls_branches[
            self.decoder.num_layers](output_memory_ir, memory_text_ir,
                                     text_token_mask_ir,'ir')
        enc_outputs_class_rgb = self.bbox_head.cls_branches[
            self.decoder.num_layers](output_memory_rgb, memory_text_rgb,
                                     text_token_mask_rgb,'rgb')
        

        cls_out_features = self.bbox_head.cls_branches[
            self.decoder.num_layers].max_text_len
        memory_common = torch.cat([output_memory_rgb, output_memory_ir], dim=1)
        reg_feat = self.bbox_head.reg_branches[
            self.decoder.num_layers](memory_common)
        reg_feat_rgb, reg_feat_ir = reg_feat.chunk(2, dim=1)
        enc_outputs_coord_unact_rgb = reg_feat_rgb + output_proposals
        enc_outputs_coord_unact_ir = reg_feat_ir + output_proposals_ir


        # NOTE The DINO selects top-k proposals according to scores of
        # multi-class classification, while DeformDETR, where the input
        # is `enc_outputs_class[..., 0]` selects according to scores of
        # binary classification.

        # we get the topk from the concatenation of the two modalities respectively
        enc_outputs_class = torch.cat([enc_outputs_class_rgb, enc_outputs_class_ir], dim=1)
        enc_outputs_coord_unact = torch.cat([enc_outputs_coord_unact_rgb, enc_outputs_coord_unact_ir], dim=1)
        topk_indices = torch.topk(
            enc_outputs_class.max(-1)[0], k=self.num_queries, dim=1)[1]

        topk_score = torch.gather(
            enc_outputs_class, 1,
            topk_indices.unsqueeze(-1).repeat(1, 1, cls_out_features))
        
        topk_coords_unact = torch.gather(
            enc_outputs_coord_unact, 1,
            topk_indices.unsqueeze(-1).repeat(1, 1, 4))
        topk_coords = topk_coords_unact.sigmoid()
        topk_coords_unact = topk_coords_unact.detach()

        query = self.query_embedding.weight[:, None, :]
        query = query.repeat(1, bs, 1).transpose(0, 1)
        # Unset dn related code for simplicity
        if self.training and self.use_dn:
            dn_label_query, dn_bbox_query, dn_mask, dn_meta = \
                self.dn_query_generator(batch_data_samples)
            query = torch.cat([dn_label_query, query], dim=1)
            reference_points = torch.cat([dn_bbox_query, topk_coords_unact],
                                         dim=1)
        else:
            reference_points = topk_coords_unact
            dn_mask, dn_meta = None, None

        reference_points = reference_points.sigmoid()

        memory = self.fusion_block(memory_rgb , memory_ir, spatial_shapes = spatial_shapes_rgb,
                                              text_feats=torch.stack([memory_text_rgb, memory_text_ir], dim=2),)
        memory_text = torch.cat([memory_text_rgb, memory_text_ir], dim=1)
        text_token_mask = torch.cat([text_token_mask_rgb, text_token_mask_ir], dim=1)
        decoder_inputs_dict = dict(
            query=query,
            memory=memory,
            reference_points=reference_points,
            dn_mask=dn_mask,
            memory_text=memory_text,
            text_attention_mask=~text_token_mask,
        )
        # NOTE DINO calculates encoder losses on scores and coordinates
        # of selected top-k encoder queries, while DeformDETR is of all
        # encoder queries.
        head_inputs_dict = dict(
            enc_outputs_class=topk_score,
            enc_outputs_coord=topk_coords,
            dn_meta=dn_meta
            ) if self.training else dict()
        # append text_feats to head_inputs_dict
        head_inputs_dict['memory_text'] = memory_text    
        head_inputs_dict['text_token_mask'] = text_token_mask_rgb

        return decoder_inputs_dict, head_inputs_dict

    def loss(self, batch_inputs: Tensor,
             batch_data_samples: SampleList) -> Union[dict, list]:
        batch_inputs_rgb = batch_inputs[0]
        batch_inputs_ir = batch_inputs[1]
        text_prompts = [
            data_samples.text for data_samples in batch_data_samples
        ]
        gt_labels = [
            data_samples.gt_instances.labels
            for data_samples in batch_data_samples
        ]
        if 'tokens_positive' in batch_data_samples[0]:
            tokens_positive = [
                data_samples.tokens_positive
                for data_samples in batch_data_samples
            ]
            positive_maps = []
            for token_positive, text_prompt, gt_label in zip(
                    tokens_positive, text_prompts, gt_labels):
                tokenized = self.language_model.tokenizer(
                    [text_prompt],
                    padding='max_length'
                    if self.language_model.pad_to_max else 'longest',
                    return_tensors='pt')
                new_tokens_positive = [
                    token_positive[label.item()] for label in gt_label
                ]
                _, positive_map = self.get_positive_map(
                    tokenized, new_tokens_positive)
                positive_maps.append(positive_map)
            new_text_prompts = text_prompts
        else:
            new_text_prompts = []
            positive_maps = []
            if len(set(text_prompts)) == 1:
                # All the text prompts are the same,
                # so there is no need to calculate them multiple times.
                tokenized, caption_string, tokens_positive, _ = \
                    self.get_tokens_and_prompts(
                        text_prompts[0], True)
                new_text_prompts = [caption_string] * len(batch_inputs_rgb)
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
        #token_positive_maps, _, _ =  self._get_tokens_positive_and_prompts_batch(
        #    batch_data_samples)
        text_dict = self.language_model(new_text_prompts)
        if self.text_feat_map is not None:
            text_dict['embedded'] = self.text_feat_map(text_dict['embedded'])

        for i, data_samples in enumerate(batch_data_samples):
            positive_map = positive_maps[i].to(
                batch_inputs_rgb.device).bool().float()
            text_token_mask = text_dict['text_token_mask'][i]
            data_samples.gt_instances.positive_maps = positive_map
            ##data_samples.gt_instances.token_positive_map = [token_positive_maps[i]]*len(data_samples.gt_instances)
            data_samples.gt_instances.text_token_mask = \
                text_token_mask.unsqueeze(0).repeat(
                    len(positive_map), 1)
        if self.use_autocast:
            with autocast(enabled=True):
                visual_features_rgb = self.extract_feat(batch_inputs_rgb,'rgb')
                visual_features_ir = self.extract_feat(batch_inputs_ir, 'ir')
        else:
            visual_features_rgb = self.extract_feat(batch_inputs_rgb, 'rgb')
            visual_features_ir = self.extract_feat(batch_inputs_ir, 'ir')
        head_inputs_dict = self.forward_transformer(visual_features_rgb, visual_features_ir, text_dict,
                                                    batch_data_samples)
        
        losses = self.bbox_head.loss(
                **head_inputs_dict, batch_data_samples=batch_data_samples)
        

        return losses

    def predict(self, batch_inputs, batch_data_samples, rescale: bool = True):
        text_prompts = []
        enhanced_text_prompts = []
        tokens_positives = []
        batch_inputs_rgb, batch_inputs_ir = batch_inputs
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
        if len(text_prompts) == 1:
            # All the text prompts are the same,
            # so there is no need to calculate them multiple times.
            _positive_maps_and_prompts = [
                self.get_tokens_positive_and_prompts(
                    text_prompts[0], custom_entities, enhanced_text_prompts[0],
                    tokens_positives[0])
            ] * len(batch_inputs_rgb)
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

        # image feature extraction
        visual_feats_rgb = self.extract_feat(batch_inputs_rgb, 'rgb')
        visual_feats_ir = self.extract_feat(batch_inputs_ir, 'ir')

        if isinstance(text_prompts[0], list):
            # chunked text prompts, only bs=1 is supported
            assert len(batch_inputs_rgb) == 1
            count = 0
            results_list = []

            entities = [[item for lst in entities[0] for item in lst]]

            for b in range(len(text_prompts[0])):
                text_prompts_once = [text_prompts[0][b]]
                token_positive_maps_once = token_positive_maps[0][b]

                if hasattr(self, 'text_dict_infer') and self.save_embeddings:
                    text_dict = self.text_dict_infer
                else:
                    text_dict = self.language_model(text_prompts_once)
                    # text feature map layer
                    if self.text_feat_map is not None:
                        text_dict['embedded'] = self.text_feat_map(
                            text_dict['embedded'])
                    if self.save_embeddings:
                        setattr(self, 'text_dict_infer', text_dict)

                batch_data_samples[
                    0].token_positive_map = token_positive_maps_once

                head_inputs_dict = self.forward_transformer(
                    copy.deepcopy(visual_feats_rgb), copy.deepcopy(visual_feats_ir), text_dict, batch_data_samples)
                pred_instances = self.bbox_head.predict(
                    **head_inputs_dict,
                    rescale=rescale,
                    batch_data_samples=batch_data_samples)[0]

                if len(pred_instances) > 0:
                    pred_instances.labels += count
                count += len(token_positive_maps_once)
                results_list.append(pred_instances)
            results_list = [results_list[0].cat(results_list)]
            is_rec_tasks = [False] * len(results_list)
        else:
            # extract text feats
            if hasattr(self, 'text_dict_infer') and self.save_embeddings:
                text_dict = self.text_dict_infer
            else:
                text_dict = self.language_model(list(text_prompts))
                # text feature map layer
                if self.text_feat_map is not None:
                    text_dict['embedded'] = self.text_feat_map(
                        text_dict['embedded'])
                if self.save_embeddings:
                    setattr(self, 'text_dict_infer', text_dict)

            is_rec_tasks = []
            for i, data_samples in enumerate(batch_data_samples):
                if token_positive_maps[i] is not None:
                    is_rec_tasks.append(False)
                else:
                    is_rec_tasks.append(True)
                data_samples.token_positive_map = token_positive_maps[i]

            head_inputs_dict = self.forward_transformer(
                visual_feats_rgb, visual_feats_ir, text_dict, batch_data_samples)
            results_list = self.bbox_head.predict(
                **head_inputs_dict,
                rescale=rescale,
                batch_data_samples=batch_data_samples)

        for data_sample, pred_instances, entity, is_rec_task in zip(
                batch_data_samples, results_list, entities, is_rec_tasks):
            if len(pred_instances) > 0:
                label_names = []
                for labels in pred_instances.labels:
                    if is_rec_task:
                        label_names.append(entity)
                        continue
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
    

    def extract_feat(self, batch_inputs: Tensor, modality: str) -> Tuple[Tensor]:
        """Extract features.

        Args:
            batch_inputs (Tensor): Image tensor, has shape (bs, dim, H, W).

        Returns:
            tuple[Tensor]: Tuple of feature maps from neck. Each feature map
            has shape (bs, dim, H, W).
        """
        
        if modality == 'rgb':
            x = self.backbone(batch_inputs)
            if self.with_neck:
                x = self.neck(x)
            self.num_feature_levels = len(x)
        else:
            x = self.backbone_ir(batch_inputs) if hasattr(self, 'backbone_ir') else self.backbone(batch_inputs)
            if self.with_neck:
                x = self.neck_ir(x)
        return x
