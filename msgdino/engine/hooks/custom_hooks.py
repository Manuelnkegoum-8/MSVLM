from mmdet.registry import HOOKS
from mmengine.structures import InstanceData
from mmdet.visualization.palette import _get_adaptive_scales, get_palette, jitter_color

from mmengine.hooks import Hook
from mmengine.fileio import get
from mmengine.runner import Runner
import torch
import time
from typing import Callable, Union
from mmengine.runner.checkpoint import (_load_checkpoint, _load_checkpoint_to_model,
                         find_latest_checkpoint, save_checkpoint, load_state_dict,
                         weights_to_cpu)
import pandas as pd
from collections import OrderedDict
import re
import logging, warnings
import os.path as osp
import mmcv
import numpy as np
from mmengine.model import BaseTTAModel, is_model_wrapper
from mmengine.dist import get_dist_info
from mmengine.fileio import FileClient, get_file_backend
from mmengine.fileio import load as load_file
from mmengine.logging import print_log
from mmengine.model import (MMDistributedDataParallel, convert_sync_batchnorm,
                            is_model_wrapper, revert_sync_batchnorm)
from collections import namedtuple
from typing import List, Optional, Sequence
from mmdet.visualization import DetLocalVisualizer as Visualizer
from mmdet.structures import DetDataSample, TrackDataSample
from mmdet.structures.bbox import BaseBoxes
from mmengine.dist import master_only

__all__ = ['CustomLoadHook', 'TrainableParamsHook', 'MSDetVisualizationHook', 'MSGroundingVisualizationHook']


class _IncompatibleKeys(
        namedtuple('IncompatibleKeys', ['missing_keys', 'unexpected_keys'])):

    def __repr__(self):
        if not self.missing_keys and not self.unexpected_keys:
            return '<All keys matched successfully>'
        return super().__repr__()

    __str__ = __repr__


@HOOKS.register_module()
class CustomLoadHook(Hook):
    def __init__(self, ckpt_path, is_pretrain=True):
        self.ckpt_path = ckpt_path
        self.is_pretrain = is_pretrain

    def before_train(self, runner):
        self.load_checkpoint(runner.model, runner.logger, self.ckpt_path, strict=True)

    def load_checkpoint(self,
                        model,
                        logger,
                        filename: str,
                        map_location: Union[str, Callable] = 'cpu',
                        strict: bool = False,
                        revise_keys: list = [(r'^module.', '')]):
        """Load checkpoint from given ``filename``.

        Args:
            filename (str): Accept local filepath, URL, ``torchvision://xxx``,
                ``open-mmlab://xxx``.
            map_location (str or callable): A string or a callable function to
                specifying how to remap storage locations.
                Defaults to 'cpu'.
            strict (bool): strict (bool): Whether to allow different params for
                the model and checkpoint.
            revise_keys (list): A list of customized keywords to modify the
                state_dict in checkpoint. Each item is a (pattern, replacement)
                pair of the regular expression operations. Defaults to strip
                the prefix 'module.' by [(r'^module\\.', '')].
        """
        checkpoint = _load_checkpoint(filename, map_location=map_location)

        if is_model_wrapper(model):
            model = model.module
        

        checkpoint = self._load_checkpoint_to_model(
            model, checkpoint, strict, revise_keys=revise_keys, logger=logger)

        self._has_loaded = True

        logger.info(f'Load checkpoint from {filename}')

        return checkpoint

    def _load_checkpoint_to_model(self,
                                   model,
                                   checkpoint,
                                   strict=False,
                                   logger=None,
                                   revise_keys=[(r'^module\.', '')]):

        # get state_dict from checkpoint
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint

        # strip prefix of state_dict
        metadata = getattr(state_dict, '_metadata', OrderedDict())
        for p, r in revise_keys:
            state_dict = OrderedDict(
                {re.sub(p, r, k): v
                for k, v in state_dict.items()})
        # Keep metadata in state_dict
        state_dict._metadata = metadata

        # load state_dict
        if self.is_pretrain:
            #load_state_dict(model, state_dict, strict, logger)
            new_state_dict = model.state_dict()
            for k in state_dict:
                if k.startswith('encoder'):
                    rgb_k = k.replace('encoder.', 'encoder_rgb.')
                    ir_k = k.replace('encoder.', 'encoder_ir.')
                    new_state_dict[rgb_k] = state_dict[k]
                    new_state_dict[ir_k] = state_dict[k]
                elif k.startswith('decoder'):
                    if state_dict[k].shape == new_state_dict[k].shape:
                        new_state_dict[k] = state_dict[k]
                    else:
                        print(f"Shape mismatch for {k}")
                        value = state_dict[k]
                        new_state_dict[k] = value.repeat(2, 1) if value.ndim == 2 else value.repeat(2)
                elif k not in new_state_dict:
                    print(f"{k} is not in the model skipping")
                    continue
                
        else:
            new_state_dict = state_dict.copy()
        self.load_state_dict(model, new_state_dict, strict, logger)
        return checkpoint

    def load_state_dict(self, module, state_dict, strict=False, logger=None):
        """Load state_dict to a module.

        This method is modified from :meth:`torch.nn.Module.load_state_dict`.
        Default value for ``strict`` is set to ``False`` and the message for
        param mismatch will be shown even if strict is False.

        Args:
            module (Module): Module that receives the state_dict.
            state_dict (OrderedDict): Weights.
            strict (bool): whether to strictly enforce that the keys
                in :attr:`state_dict` match the keys returned by this module's
                :meth:`~torch.nn.Module.state_dict` function. Defaults to False.
            logger (:obj:`logging.Logger`, optional): Logger to log the error
                message. If not specified, print function will be used.
        """
        unexpected_keys = []
        missing_keys = []
        err_msg = []

        # copy state_dict so _load_from_state_dict can modify it
        metadata = getattr(state_dict, '_metadata', None)
        state_dict = state_dict.copy()
        if metadata is not None:
            state_dict._metadata = metadata

        # use _load_from_state_dict to enable checkpoint version control
        def load(module, local_state_dict, prefix=''):
            # recursively check parallel module in case that the model has a
            # complicated structure, e.g., nn.Module(nn.Module(DDP))
            if is_model_wrapper(module) or isinstance(module, BaseTTAModel):
                module = module.module
            local_metadata = {} if metadata is None else metadata.get(
                prefix[:-1], {})
            module._load_from_state_dict(local_state_dict, prefix, local_metadata,
                                        True, missing_keys, unexpected_keys,
                                        err_msg)
            for name, child in module._modules.items():
                if child is not None:
                    child_prefix = prefix + name + '.'
                    child_state_dict = {
                        k: v
                        for k, v in local_state_dict.items()
                        if k.startswith(child_prefix)
                    }
                    load(child, child_state_dict, child_prefix)

            # Note that the hook can modify missing_keys and unexpected_keys.
            incompatible_keys = _IncompatibleKeys(missing_keys, unexpected_keys)
            if hasattr(module, '_load_state_dict_post_hooks'):
                for hook in module._load_state_dict_post_hooks.values():
                    out = hook(module, incompatible_keys)
                    assert out is None, (
                        'Hooks registered with '
                        '``register_load_state_dict_post_hook`` are not expected '
                        'to return new values, if incompatible_keys need to be '
                        'modified, it should be done inplace.')

        load(module, state_dict)
        load = None  # break load->load reference cycle

        # ignore "num_batches_tracked" of BN layers
        missing_keys = [
            key for key in missing_keys if 'num_batches_tracked' not in key
        ]

        if unexpected_keys:
            err_msg.append('unexpected key in source '
                        f'state_dict: {", ".join(unexpected_keys)}\n')
        if missing_keys:
            err_msg.append(
                f'missing keys in source state_dict: {", ".join(missing_keys)}\n')

        rank, _ = get_dist_info()
        if len(err_msg) > 0 and rank == 0:
            err_msg.insert(
                0, 'The model and loaded state dict do not match exactly\n')
            err_msg = '\n'.join(err_msg)
            if strict:
                raise RuntimeError(err_msg)
            else:
                print_log(err_msg, logger=logger, level=logging.WARNING)


@HOOKS.register_module()
class TrainableParamsHook(Hook):
    """A hook to make certain parameters trainable or non-trainable."""

    def __init__(self, ignore_params: List[str]):
        self.ignore_params = ignore_params


    def before_train(self, runner):

        if is_model_wrapper(runner.model):
            model = runner.model.module
        else:
            model = runner.model

        for name, param in model.named_parameters():
            # Use re.search to allow regex patterns like 'dyhead_tower.*attention'
            if any(re.search(pattern, name) for pattern in self.ignore_params):
                param.requires_grad = False

        logger = runner.logger
        logger.info(f'Trainable parameters: {sum([p.numel() for p in model.parameters() if p.requires_grad])}')

    def before_test(self, runner):

        if is_model_wrapper(runner.model):
            model = runner.model.module
        else:
            model = runner.model

        logger = runner.logger
        logger.info(f'Total parameters: {sum([p.numel() for p in model.parameters()])}')



@HOOKS.register_module()
class MSDetVisualizationHook(Hook):
    """Detection Visualization Hook. Used to visualize validation and testing
    process prediction results.

    In the testing phase:

    1. If ``show`` is True, it means that only the prediction results are
        visualized without storing data, so ``vis_backends`` needs to
        be excluded.
    2. If ``test_out_dir`` is specified, it means that the prediction results
        need to be saved to ``test_out_dir``. In order to avoid vis_backends
        also storing data, so ``vis_backends`` needs to be excluded.
    3. ``vis_backends`` takes effect if the user does not specify ``show``
        and `test_out_dir``. You can set ``vis_backends`` to WandbVisBackend or
        TensorboardVisBackend to store the prediction result in Wandb or
        Tensorboard.

    Args:
        draw (bool): whether to draw prediction results. If it is False,
            it means that no drawing will be done. Defaults to False.
        interval (int): The interval of visualization. Defaults to 50.
        score_thr (float): The threshold to visualize the bboxes
            and masks. Defaults to 0.3.
        show (bool): Whether to display the drawn image. Default to False.
        wait_time (float): The interval of show (s). Defaults to 0.
        test_out_dir (str, optional): directory where painted images
            will be saved in testing process.
        backend_args (dict, optional): Arguments to instantiate the
            corresponding backend. Defaults to None.
    """

    def __init__(self,
                 draw: bool = False,
                 interval: int = 50,
                 score_thr: float = 0.3,
                 show: bool = False,
                 wait_time: float = 0.,
                 test_out_dir: Optional[str] = None,
                 dataset_meta: Optional[dict] = None,
                 remove_padding:int = 0,
                 backend_args: dict = None):
        self._visualizer: Visualizer = MSDetLocalVisualizer.get_instance(
            name='det_val_visualizer',
            vis_backends=dict(type='LocalVisBackend', save_dir='./vis')
        )
        self.interval = interval
        self.score_thr = score_thr
        self.remove_padding = remove_padding
        self.show = show
        if self.show:
            # No need to think about vis backends.
            self._visualizer._vis_backends = {}
            warnings.warn('The show is True, it means that only '
                          'the prediction results are visualized '
                          'without storing data, so vis_backends '
                          'needs to be excluded.')
        if dataset_meta is not None:
            self._visualizer._dataset_meta = dataset_meta
        self.wait_time = wait_time
        self.backend_args = backend_args
        self.draw = draw
        self.test_out_dir = test_out_dir
        self._test_index = 0

    def after_val_iter(self, runner: Runner, batch_idx: int, data_batch: dict,
                       outputs: Sequence[DetDataSample]) -> None:
        """Run after every ``self.interval`` validation iterations.

        Args:
            runner (:obj:`Runner`): The runner of the validation process.
            batch_idx (int): The index of the current batch in the val loop.
            data_batch (dict): Data from dataloader.
            outputs (Sequence[:obj:`DetDataSample`]]): A batch of data samples
                that contain annotations and predictions.
        """
        if self.draw is False:
            return

        # There is no guarantee that the same batch of images
        # is visualized for each evaluation.
        total_curr_iter = runner.iter + batch_idx

        # Visualize only the first data # rgb
        img_path_rgb = outputs[0].img_path_rgb
        img_path_ir = outputs[0].img_path_ir
        img_bytes_rgb = get(img_path_rgb, backend_args=self.backend_args)
        img_rgb = mmcv.imfrombytes(img_bytes_rgb, channel_order='rgb')
        img_bytes_ir = get(img_path_ir, backend_args=self.backend_args)
        img_ir = mmcv.imfrombytes(img_bytes_ir, channel_order='rgb')
        # Remove padding if needed
        if self.remove_padding > 0:
            img_rgb = img_rgb[self.remove_padding:-self.remove_padding, self.remove_padding:-self.remove_padding, :]
            img_ir = img_ir[self.remove_padding:-self.remove_padding, self.remove_padding:-self.remove_padding, :]
        if total_curr_iter % self.interval == 0:
            self._visualizer.add_datasample(
                osp.basename(img_path_rgb) if self.show else 'val_img',
                img_rgb,
                img_ir,
                data_sample=outputs[0],
                show=self.show,
                wait_time=self.wait_time,
                pred_score_thr=self.score_thr,
                draw_gt=False,
                step=total_curr_iter)

    def after_test_iter(self, runner: Runner, batch_idx: int, data_batch: dict,
                        outputs: Sequence[DetDataSample]) -> None:
        """Run after every testing iterations.

        Args:
            runner (:obj:`Runner`): The runner of the testing process.
            batch_idx (int): The index of the current batch in the val loop.
            data_batch (dict): Data from dataloader.
            outputs (Sequence[:obj:`DetDataSample`]): A batch of data samples
                that contain annotations and predictions.
        """
        if self.draw is False:
            return

        if self.test_out_dir is not None:
            self.test_out_dir = osp.join(runner.work_dir, runner.timestamp,
                                         self.test_out_dir)
            mkdir_or_exist(self.test_out_dir)

        for data_sample in outputs:
            self._test_index += 1

            img_path_rgb = data_sample.img_path_rgb
            img_bytes_rgb = get(img_path_rgb, backend_args=self.backend_args)
            img_rgb = mmcv.imfrombytes(img_bytes_rgb, channel_order='rgb')

            img_path_ir = data_sample.img_path_ir
            img_bytes_ir = get(img_path_ir, backend_args=self.backend_args)
            img_ir = mmcv.imfrombytes(img_bytes_ir, channel_order='rgb')

            # Remove padding if needed
            if self.remove_padding > 0:
                img_rgb = img_rgb[self.remove_padding:-self.remove_padding, self.remove_padding:-self.remove_padding, :]
                img_ir = img_ir[self.remove_padding:-self.remove_padding, self.remove_padding:-self.remove_padding, :]

            out_file = None
            if self.test_out_dir is not None:
                out_file = osp.basename(img_path_rgb)
                out_file = osp.join(self.test_out_dir, out_file)

            self._visualizer.add_datasample(
                osp.basename(img_path_rgb) if self.show else 'test_img',
                img_rgb,
                img_ir,
                data_sample=data_sample,
                show=self.show,
                wait_time=self.wait_time,
                pred_score_thr=self.score_thr,
                draw_gt=False,
                out_file=out_file,
                step=self._test_index)


from mmengine.utils import mkdir_or_exist

from mmdet.visualization.palette import _get_adaptive_scales

@HOOKS.register_module()
class MSGroundingVisualizationHook(MSDetVisualizationHook):

    def after_test_iter(self, runner: Runner, batch_idx: int, data_batch: dict,
                        outputs: Sequence[DetDataSample]) -> None:
        """Run after every testing iterations.

        Args:
            runner (:obj:`Runner`): The runner of the testing process.
            batch_idx (int): The index of the current batch in the val loop.
            data_batch (dict): Data from dataloader.
            outputs (Sequence[:obj:`DetDataSample`]): A batch of data samples
                that contain annotations and predictions.
        """
        if self.draw is False:
            return

        if self.test_out_dir is not None:
            self.test_out_dir = osp.join(runner.work_dir, runner.timestamp,
                                         self.test_out_dir)
            mkdir_or_exist(self.test_out_dir)

        for data_sample in outputs:
            data_sample = data_sample.cpu()

            self._test_index += 1

            img_path_rgb = data_sample.img_path_rgb
            img_bytes_rgb = get(img_path_rgb, backend_args=self.backend_args)
            img_rgb = mmcv.imfrombytes(img_bytes_rgb, channel_order='rgb')

            img_path_ir = data_sample.img_path_ir
            img_bytes_ir = get(img_path_ir, backend_args=self.backend_args)
            img_ir = mmcv.imfrombytes(img_bytes_ir, channel_order='rgb')

            # Remove padding if needed
            if self.remove_padding > 0:
                img_rgb = img_rgb[self.remove_padding:-self.remove_padding, self.remove_padding:-self.remove_padding, :]
                img_ir = img_ir[self.remove_padding:-self.remove_padding, self.remove_padding:-self.remove_padding, :]
            out_file = None
            if self.test_out_dir is not None:
                out_file = osp.basename(img_path_rgb)
                out_file = osp.join(self.test_out_dir, out_file)

            text = data_sample.text
            if isinstance(text, str):  # VG
                gt_instances = data_sample.gt_instances
                tokens_positive = data_sample.tokens_positive
                if 'phrase_ids' in data_sample:
                    # flickr30k
                    gt_labels = data_sample.phrase_ids
                else:
                    gt_labels = gt_instances.labels
                gt_bboxes = gt_instances.get('bboxes', None)
                if gt_bboxes is not None and isinstance(gt_bboxes, BaseBoxes):
                    gt_instances.bboxes = gt_bboxes.tensor
                pred_instances = data_sample.pred_instances
                pred_instances = pred_instances[
                    pred_instances.scores > self.score_thr]
                pred_labels = pred_instances.labels
                pred_bboxes = pred_instances.bboxes
                pred_scores = pred_instances.scores

                max_label = 0
                if len(gt_labels) > 0:
                    max_label = max(gt_labels)
                if len(pred_labels) > 0:
                    max_label = max(max(pred_labels), max_label)

                max_label = int(max(max_label, 0))
                palette = np.random.randint(0, 256, size=(max_label + 1, 3))
                bbox_palette = [tuple(c) for c in palette]
                # bbox_palette = get_palette('random', max_label + 1)
                if len(gt_labels) >= len(pred_labels):
                    colors = [bbox_palette[label] for label in gt_labels]
                else:
                    colors = [bbox_palette[label] for label in pred_labels]
                
                self._visualizer.set_image(img_rgb)

                for label, bbox, color in zip(gt_labels, gt_bboxes, colors):
                    self._visualizer.draw_bboxes(
                        bbox, edge_colors=color, face_colors=color, alpha=0.3)
                    self._visualizer.draw_bboxes(
                        bbox, edge_colors=color, alpha=1)

                drawn_img = self._visualizer.get_image()

                new_image = np.ones(
                    (100, img_rgb.shape[1], 3), dtype=np.uint8) * 255
                self._visualizer.set_image(new_image)

                if tokens_positive == -1:  # REC
                    gt_tokens_positive = [[]]
                else:  # Phrase Grounding
                    gt_tokens_positive = [
                        tokens_positive[label] for label in gt_labels
                    ]
                split_by_character = [char for char in text]
                characters = []
                start_index = 0
                end_index = 0
                for w in split_by_character:
                    end_index += len(w)
                    is_find = False
                    for i, positive in enumerate(gt_tokens_positive):
                        for p in positive:
                            if start_index >= p[0] and end_index <= p[1]:
                                characters.append([w, colors[i]])
                                is_find = True
                                break
                        if is_find:
                            break
                    if not is_find:
                        characters.append([w, (0, 0, 0)])
                    start_index = end_index

                drawn_text = draw_all_character(self._visualizer, characters,
                                                img_rgb.shape[1])
                drawn_gt_img = np.concatenate((drawn_img, drawn_text), axis=0)

                self._visualizer.set_image(img_rgb)

                for label, bbox, color in zip(pred_labels, pred_bboxes,
                                              colors):
                    self._visualizer.draw_bboxes(
                        bbox, edge_colors=color, face_colors=color, alpha=0.3)
                    self._visualizer.draw_bboxes(
                        bbox, edge_colors=color, alpha=1)
                areas = (pred_bboxes[:, 3] - pred_bboxes[:, 1]) * (
                    pred_bboxes[:, 2] - pred_bboxes[:, 0])
                scales = _get_adaptive_scales(areas)
                score = [str(round(s.item(), 2)) for s in pred_scores]
                font_sizes = [int(13 * scales[i]) for i in range(len(scales))]
                self._visualizer.draw_texts(
                    score,
                    pred_bboxes[:, :2].int(),
                    colors=(255, 255, 255),
                    font_sizes=font_sizes,
                    bboxes=[{
                        'facecolor': 'black',
                        'alpha': 0.8,
                        'pad': 0.7,
                        'edgecolor': 'none'
                    }] * len(pred_bboxes))

                drawn_img = self._visualizer.get_image()

                new_image = np.ones(
                    (100, img_rgb.shape[1], 3), dtype=np.uint8) * 255
                self._visualizer.set_image(new_image)
                drawn_text = draw_all_character(self._visualizer, characters,
                                                img_rgb.shape[1])
                drawn_pred_img = np.concatenate((drawn_img, drawn_text),
                                                axis=0)
                drawn_img = np.concatenate((drawn_gt_img, drawn_pred_img),
                                           axis=1)

                if self.show:
                    self._visualizer.show(
                        drawn_img,
                        win_name=osp.basename(img_path_rgb),
                        wait_time=self.wait_time)
                if out_file is not None:
                    mmcv.imwrite(drawn_img[..., ::-1], out_file)
                else:
                    self.add_image('test_img', drawn_img, self._test_index)
            else:  # OD
                self._visualizer.add_datasample(
                    osp.basename(img_path_rgb) if self.show else 'test_img',
                    img_rgb,
                    img_ir,
                    data_sample=data_sample,
                    draw_gt=False,
                    show=self.show,
                    wait_time=self.wait_time,
                    pred_score_thr=self.score_thr,
                    out_file=out_file,
                    step=self._test_index)



def draw_all_character(visualizer, characters, w):
    start_index = 2
    y_index = 5
    for char in characters:
        if isinstance(char, str):
            visualizer.draw_texts(
                str(char),
                positions=np.array([start_index, y_index]),
                colors=(0, 0, 0),
                font_families='monospace')
            start_index += len(char) * 8
        else:
            visualizer.draw_texts(
                str(char[0]),
                positions=np.array([start_index, y_index]),
                colors=char[1],
                font_families='monospace')
            start_index += len(char[0]) * 8

        if start_index > w - 10:
            start_index = 2
            y_index += 15

    drawn_text = visualizer.get_image()
    return drawn_text


def rbox_to_poly_np(rboxes):
    """
        Convert rotated bounding boxes to polygons.
    """
    N = rboxes.shape[0]
    if N == 0:
        return rboxes.new_zeros((rboxes.size(0), 8))
    x_ctr, y_ctr, width, height, angle = rboxes.select(1, 0), rboxes.select(
        1, 1), rboxes.select(1, 2), rboxes.select(1, 3), rboxes.select(1, 4)
    tl_x, tl_y, br_x, br_y = \
        -width * 0.5, -height * 0.5, \
        width * 0.5, height * 0.5
    rects = torch.stack([tl_x, br_x, br_x, tl_x, tl_y, tl_y, br_y, br_y],
                        dim=0).reshape(2, 4, N).permute(2, 0, 1)
    sin, cos = torch.sin(angle), torch.cos(angle)
    M = torch.stack([cos, -sin, sin, cos], dim=0).reshape(2, 2,
                                                          N).permute(2, 0, 1)
    polys = M.matmul(rects).permute(2, 1, 0).reshape(-1, N).transpose(1, 0)
    polys[:, ::2] += x_ctr.unsqueeze(1)
    polys[:, 1::2] += y_ctr.unsqueeze(1)

    return polys


class MSDetLocalVisualizer(Visualizer):
    def _draw_instances(self, image: np.ndarray, instances: ['InstanceData'],
                        classes: Optional[List[str]],
                        palette: Optional[List[tuple]]) -> np.ndarray:
        """Draw instances of GT or prediction.

        Args:
            image (np.ndarray): The image to draw.
            instances (:obj:`InstanceData`): Data structure for
                instance-level annotations or predictions.
            classes (List[str], optional): Category information.
            palette (List[tuple], optional): Palette information
                corresponding to the category.

        Returns:
            np.ndarray: the drawn image which channel is RGB.
        """
        self.set_image(image)

        if 'bboxes' in instances and instances.bboxes.sum() > 0:
            bboxes = instances.bboxes
            labels = instances.labels
            max_label = int(max(labels) if len(labels) > 0 else 0)
            text_palette = get_palette(self.text_color, max_label + 1)
            text_colors = [text_palette[label] for label in labels]

            bbox_color = palette if self.bbox_color is None \
                else self.bbox_color
            bbox_palette = get_palette(bbox_color, max_label + 1)
            colors = [bbox_palette[label] for label in labels]

            if bboxes.size(-1) == 5:
                # convert rotated bboxes to horizontal bboxes for visualization
                polys = rbox_to_poly_np(bboxes)
                polys = polys.cpu().numpy().reshape(-1, 4, 2)
                polys = [poly for poly in polys]
                self.draw_polygons(
                    polys,
                    edge_colors=colors,
                    alpha=self.alpha,
                    line_widths=self.line_width
                )

                positions = np.array([poly[0] for poly in polys])
                areas = (bboxes[:, 2] * bboxes[:, 3]).cpu().numpy()
            else:
                self.draw_bboxes(
                    bboxes,
                    edge_colors=colors,
                    alpha=self.alpha,
                    line_widths=self.line_width)

                positions = bboxes[:, :2] + self.line_width
                areas = (bboxes[:, 3] - bboxes[:, 1]) * (
                    bboxes[:, 2] - bboxes[:, 0])
            scales = _get_adaptive_scales(areas)

            for i, (pos, label) in enumerate(zip(positions, labels)):
                if 'label_names' in instances:
                    label_text = instances.label_names[i]
                else:
                    label_text = classes[
                        label] if classes is not None else f'class {label}'
                if 'scores' in instances:
                    score = round(float(instances.scores[i]) * 100, 1)
                    label_text += f': {score}'

                self.draw_texts(
                    label_text,
                    pos,
                    colors=text_colors[i],
                    font_sizes=int(13 * scales[i]),
                    bboxes=[{
                        'facecolor': 'black',
                        'alpha': 0.8,
                        'pad': 0.7,
                        'edgecolor': 'none'
                    }])

        
        return self.get_image()
    @master_only
    def add_datasample(
            self,
            name: str,
            image: np.ndarray,
            image_ir: np.ndarray,
            data_sample: Optional['DetDataSample'] = None,
            draw_gt: bool = True,
            draw_pred: bool = True,
            show: bool = False,
            wait_time: float = 0,
            # TODO: Supported in mmengine's Viusalizer.
            out_file: Optional[str] = None,
            pred_score_thr: float = 0.3,
            step: int = 0) -> None:
        """Draw datasample and save to all backends.

        - If GT and prediction are plotted at the same time, they are
        displayed in a stitched image where the left image is the
        ground truth and the right image is the prediction.
        - If ``show`` is True, all storage backends are ignored, and
        the images will be displayed in a local window.
        - If ``out_file`` is specified, the drawn image will be
        saved to ``out_file``. t is usually used when the display
        is not available.

        Args:
            name (str): The image identifier.
            image (np.ndarray): The image to draw.
            data_sample (:obj:`DetDataSample`, optional): A data
                sample that contain annotations and predictions.
                Defaults to None.
            draw_gt (bool): Whether to draw GT DetDataSample. Default to True.
            draw_pred (bool): Whether to draw Prediction DetDataSample.
                Defaults to True.
            show (bool): Whether to display the drawn image. Default to False.
            wait_time (float): The interval of show (s). Defaults to 0.
            out_file (str): Path to output file. Defaults to None.
            pred_score_thr (float): The threshold to visualize the bboxes
                and masks. Defaults to 0.3.
            step (int): Global step value to record. Defaults to 0.
        """
        image = image.clip(0, 255).astype(np.uint8)
        image_ir = image_ir.clip(0, 255).astype(np.uint8)
        classes = self.dataset_meta.get('classes', None)
        palette = self.dataset_meta.get('palette', None)
        gt_img_data = None
        gt_img_data_ir = None
        pred_img_data = None
        pred_img_data_ir = None

        if data_sample is not None:
            data_sample = data_sample.cpu()

        if draw_gt and data_sample is not None:
            gt_img_data = image
            gt_img_data_ir = image_ir
            if 'gt_instances' in data_sample:
                gt_img_data = self._draw_instances(image,
                                                   data_sample.gt_instances,
                                                   classes, palette)
                gt_img_data_ir = self._draw_instances(image_ir,
                                                   data_sample.gt_instances,
                                                   classes, palette)
            

        if draw_pred and data_sample is not None:
            pred_img_data = image
            pred_img_data_ir = image_ir
            if 'pred_instances' in data_sample:
                pred_instances = data_sample.pred_instances
                pred_instances = pred_instances[
                    pred_instances.scores > pred_score_thr]
                pred_img_data = self._draw_instances(image, pred_instances,
                                                     classes, palette)
                pred_img_data_ir = self._draw_instances(image_ir, pred_instances,
                                                     classes, palette)

            

        if gt_img_data is not None and pred_img_data is not None:
            drawn_img = np.concatenate((gt_img_data, pred_img_data), axis=1)
            drawn_img_ir = np.concatenate((gt_img_data_ir, pred_img_data_ir), axis=1)
            drawn_img = np.concatenate((drawn_img, drawn_img_ir), axis=0)
        elif gt_img_data is not None:
            drawn_img = gt_img_data
            drawn_img_ir = gt_img_data_ir
            drawn_img = np.concatenate((drawn_img, drawn_img_ir), axis=0)
        elif pred_img_data is not None:
            drawn_img = pred_img_data
            drawn_img_ir = pred_img_data_ir
            drawn_img = np.concatenate((drawn_img, drawn_img_ir), axis=0)
        else:
            # Display the original image directly if nothing is drawn.
            drawn_img = image
            drawn_img_ir = image_ir
            drawn_img = np.concatenate((drawn_img, drawn_img_ir), axis=0)

        # It is convenient for users to obtain the drawn image.
        # For example, the user wants to obtain the drawn image and
        # save it as a video during video inference.
        self.set_image(drawn_img)

        if show:
            self.show(drawn_img, win_name=name, wait_time=wait_time)

        if out_file is not None:
            mmcv.imwrite(drawn_img[..., ::-1], out_file)
        else:
            self.add_image(name, drawn_img, step)

import seaborn as sns
def random_color(seed):
    """Random a color according to the input seed."""
    if sns is None:
        raise RuntimeError('motmetrics is not installed,\
                 please install it by: pip install seaborn')
    np.random.seed(seed)
    colors = sns.color_palette()
    color = colors[np.random.choice(range(len(colors)))]
    color = tuple([int(255 * c) for c in color])
    return color



import json
@HOOKS.register_module()
class SaveFewShotMetricHook(Hook):
    """Append best metric after training to a global CSV."""
    def __init__(self, monitor='coco/bbox_mAP_50', rule='greater', summary_file='coco_metrics_summary.csv'):
        self.summary_file = summary_file
        self.monitor = monitor
        self.rule = rule
        self.best_metric = None
        self.save_metrics = None

    def after_val_epoch(self, runner, metrics=None):
        if metrics is None or self.monitor not in metrics:
            logger = runner.logger
            logger.warning(f'The metric {self.monitor} is not found. '
                           'Skip updating best metric.')
            return

        current_metric = metrics[self.monitor]
        is_better = (
            self.best_metric is None or
            (self.rule == 'greater' and current_metric > self.best_metric) or
            (self.rule == 'less' and current_metric < self.best_metric)
        )

        if is_better:
            self.best_metric = current_metric
            self.save_metrics = metrics
    
    def after_train(self, runner):
        if self.save_metrics is None:
            return
        
        rank, _ = get_dist_info()
        save_path = osp.dirname(runner.work_dir)
        summary_file = osp.join(save_path, self.summary_file)
        logger = runner.logger
        if rank == 0:
            if osp.exists(summary_file):
                df = pd.read_csv(summary_file)
            else:
                df = pd.DataFrame()
            new_row = pd.DataFrame([self.save_metrics])
            df = pd.concat([df, new_row], ignore_index=True)
            df.to_csv(summary_file, index=False)
            logger.info(f'Saved best metrics to {summary_file}')



@HOOKS.register_module()
class FPSHook(Hook):
    def __init__(self, interval=50, warmup=5, eval_fps=False):
        self.interval = interval
        self.warmup = warmup
        self.start_time = None
        self.image_count = 0
        self.fps_list = []
        self.eval_fps = eval_fps


    def before_test_iter(self, runner, batch_idx, data_batch=None):
        if not self.eval_fps:
            return
        # Warmup iterations (skip timing)
        if batch_idx == self.warmup:
            torch.cuda.synchronize()
            self.start_time = time.time()
            self.image_count = 0

    def after_test_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        # Only start counting after warmup
        if batch_idx >= self.warmup and self.eval_fps:
            self.image_count += len(data_batch['data_samples'])

            if (batch_idx + 1) % self.interval == 0:
                torch.cuda.synchronize()
                elapsed = time.time() - self.start_time
                fps = self.image_count / elapsed
                self.fps_list.append(fps)
                runner.logger.info(f"[FPSHook] Iter {batch_idx+1}: {fps:.2f} FPS")

    def after_test_epoch(self, runner, metrics=None):
        if self.fps_list :
            avg_fps = sum(self.fps_list) / len(self.fps_list)
            runner.logger.info(f"[FPSHook] Average FPS: {avg_fps:.2f}")