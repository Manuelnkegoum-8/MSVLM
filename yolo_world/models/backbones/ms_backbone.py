# Copyright (c) OpenMMLab. All rights reserved.
from abc import ABCMeta, abstractmethod
import os
from typing import List, Sequence, Union, Tuple
import torch
import torch.nn as nn
from mmcv.cnn import build_plugin_layer
from mmdet.utils import ConfigType, OptMultiConfig
from mmcv.cnn import ConvModule, DepthwiseSeparableConvModule
from mmdet.models.backbones.csp_darknet import CSPLayer, Focus
from mmdet.utils import ConfigType, OptMultiConfig
from mmyolo.registry import MODELS
from mmyolo.models.layers import CSPLayerWithTwoConv, SPPFBottleneck
from mmyolo.models.utils import make_divisible, make_round
from mmyolo.models.backbones.base_backbone import BaseBackbone
from mmyolo.registry import MODELS
import copy
from mmyolo.models.backbones import YOLOv8CSPDarknet


@MODELS.register_module()
class MSBaseBackbone(BaseBackbone):
    def __init__(self,
                 **kwargs):
        super().__init__(**kwargs)
        self.stem_ir = self.build_stem_layer()
        self.layers_ir = ['stem_ir']
        for idx, setting in enumerate(self.arch_setting):
            stage = []
            stage += self.build_stage_layer(idx, setting)
            if self.plugins is not None:
                stage += self.make_stage_plugins(self.plugins, idx, setting)
            self.add_module(f'stage_ir{idx + 1}', nn.Sequential(*stage))
            self.layers_ir.append(f'stage_ir{idx + 1}')
        

    def _freeze_stages(self):
        """Freeze the parameters of the specified stage so that they are no
        longer updated."""
        if self.frozen_stages >= 0:
            for i in range(self.frozen_stages + 1):
                m = getattr(self, self.layers[i])
                m_ir = getattr(self, self.layers_ir[i])
                m.eval()
                m_ir.eval()
                for param in m.parameters():
                    param.requires_grad = False
                for param in m_ir.parameters():
                    param.requires_grad = False

    def forward(self, x: torch.Tensor) -> tuple:
        """Forward batch_inputs from the data_preprocessor."""
        x_vis = x[:, :3, :, :]
        x_ir = x[:, 3:, :, :]
        outs = []
        outs_ir = []
        for i, (layer_name_vis, layer_name_ir) in enumerate(zip(self.layers, self.layers_ir)):
            layer = getattr(self, layer_name_vis)
            layer_ir = getattr(self, layer_name_ir)
            x_vis = layer(x_vis)
            x_ir = layer_ir(x_ir)
            if i in self.out_indices:
                outs.append(x_vis)
                outs_ir.append(x_ir)
        return tuple(outs), tuple(outs_ir)

@MODELS.register_module()
class MSYOLOv8CSPDarknet(MSBaseBackbone, YOLOv8CSPDarknet):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
    
