from mmyolo.registry import HOOKS
from typing import List, Optional, Sequence
import os.path as osp
from mmengine.runner import Runner
import warnings
import pandas as pd
from mmengine.dist import get_dist_info
from mmengine.model import BaseTTAModel, is_model_wrapper
from mmengine.hooks import Hook
from mmengine.fileio import get
import os.path as osp
from mmengine.utils import mkdir_or_exist
import mmcv
import numpy as np
import torch
import time
from collections import namedtuple
from typing import List, Optional, Sequence
from mmdet.visualization import DetLocalVisualizer as Visualizer
from mmdet.structures import DetDataSample, TrackDataSample
from mmdet.structures.bbox import BaseBoxes
from mmengine.dist import master_only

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
            # if the name of the params contains one of the ignore_params, set requires_grad to False
            if any(ignored in name for ignored in self.ignore_params):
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




import torch
import time
from mmengine.hooks import Hook
from mmengine.registry import HOOKS


@HOOKS.register_module()
class FPSHook(Hook):
    def __init__(self, interval=50, warmup=10, eval_fps=True, sync_ddp=False):
        self.interval = interval
        self.warmup = warmup
        self.eval_fps = eval_fps
        self.sync_ddp = sync_ddp
        self.reset()

    def reset(self):
        self.start_event = None
        self.end_event = None
        self.image_count = 0
        self.fps_list = []
        self.started = False

    # -------------------------
    # Epoch reset
    # -------------------------
    def before_test_epoch(self, runner):
        self.reset()

    # -------------------------
    # Start timing after warmup
    # -------------------------
    def before_test_iter(self, runner, batch_idx, data_batch=None):
        if not self.eval_fps:
            return

        if batch_idx == self.warmup:
            self.start_event = torch.cuda.Event(enable_timing=True)
            self.end_event = torch.cuda.Event(enable_timing=True)
            self.start_event.record()
            self.started = True
            self.image_count = 0

    # -------------------------
    # Count samples
    # -------------------------
    def after_test_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        if not self.eval_fps or not self.started:
            return

        # batch size-safe counting
        if isinstance(data_batch, dict) and "data_samples" in data_batch:
            self.image_count += len(data_batch["data_samples"])
        else:
            self.image_count += 1

        # interval check
        if (batch_idx - self.warmup + 1) % self.interval == 0:
            self.end_event.record()
            torch.cuda.synchronize()

            elapsed = self.start_event.elapsed_time(self.end_event) / 1000.0  # ms → s
            fps = self.image_count / elapsed

            self.fps_list.append(fps)

            runner.logger.info(
                f"[FPSHook] Iter {batch_idx+1}: {fps:.2f} FPS "
                f"({self.image_count} imgs, {elapsed:.2f}s)"
            )

            # restart interval
            self.start_event.record()
            self.image_count = 0

    # -------------------------
    # Final report
    # -------------------------
    def after_test_epoch(self, runner, metrics=None):
        if not self.fps_list:
            return

        avg_fps = sum(self.fps_list) / len(self.fps_list)

        runner.logger.info(
            f"[FPSHook] Average FPS: {avg_fps:.2f} "
            f"over {len(self.fps_list)} intervals"
        )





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


@HOOKS.register_module()
class MSDetLocalVisualizer(Visualizer):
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
                 dataset_meta: Optional[dict] = None,
                 test_out_dir: Optional[str] = None,
                 backend_args: dict = None):
        self._visualizer: Visualizer = MSDetLocalVisualizer.get_instance(
            name='det_val_visualizer',
            vis_backends=dict(type='LocalVisBackend', save_dir='./vis')
        )
        self.interval = interval
        self.score_thr = score_thr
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