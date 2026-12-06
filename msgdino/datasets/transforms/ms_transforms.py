# Copyright (c) OpenMMLab. All rights reserved.
import copy
import inspect
import math
import warnings
from typing import List, Optional, Sequence, Tuple, Union
from abc import ABCMeta, abstractmethod
import cv2
import mmcv
import numpy as np
from mmcv.image import imresize
from mmcv.image.geometric import _scale_size
from mmcv.transforms import BaseTransform
from mmcv.transforms import Pad as MMCV_Pad
from mmcv.transforms import RandomFlip as MMCV_RandomFlip
from mmdet.datasets.transforms import Resize
from mmcv.transforms import RandomChoiceResize 
from mmcv.transforms.utils import avoid_cache_randomness, cache_randomness
from mmengine.dataset import BaseDataset
from mmengine.utils import is_str
from numpy import random
from mmdet.datasets.transforms import Pad as MMDET_Pad
from mmdet.datasets.transforms import Mosaic as MMDET_Mosaic
from mmdet.datasets.transforms import RandomAffine as MMDET_RandomAffine
from mmdet.registry import TRANSFORMS
from mmdet.structures.bbox import HorizontalBoxes, autocast_box_type
from mmdet.structures.mask import BitmapMasks, PolygonMasks
from mmdet.utils import log_img_scale
import collections.abc
try:
    from imagecorruptions import corrupt
except ImportError:
    corrupt = None

try:
    import albumentations
    from albumentations import Compose
except ImportError:
    albumentations = None
    Compose = None

Number = Union[int, float]

__all__ = [
    'MSRandomFlip',
    'MSResize',
    'MSFixScaleResize',
    'MSPhotoMetricDistortion',
    'MSMinIoURandomCrop',
    'MSExpand',
    
]

@TRANSFORMS.register_module()
class MSRandomFlip(MMCV_RandomFlip):
    def _record_homography_matrix(self, results: dict) -> None:
        """Record the homography matrix for the RandomFlip."""
        cur_dir = results['flip_direction']
        h, w = results['img_rgb'].shape[:2]

        if cur_dir == 'horizontal':
            homography_matrix = np.array([[-1, 0, w], [0, 1, 0], [0, 0, 1]],
                                         dtype=np.float32)
        elif cur_dir == 'vertical':
            homography_matrix = np.array([[1, 0, 0], [0, -1, h], [0, 0, 1]],
                                         dtype=np.float32)
        elif cur_dir == 'diagonal':
            homography_matrix = np.array([[-1, 0, w], [0, -1, h], [0, 0, 1]],
                                         dtype=np.float32)
        else:
            homography_matrix = np.eye(3, dtype=np.float32)

        if results.get('homography_matrix', None) is None:
            results['homography_matrix'] = homography_matrix
        else:
            results['homography_matrix'] = homography_matrix @ results[
                'homography_matrix']

    @autocast_box_type()
    def _flip(self, results: dict) -> None:
        """Flip images, bounding boxes, and semantic segmentation map."""
        # flip image
        results['img_rgb'] = mmcv.imflip(
            results['img_rgb'], direction=results['flip_direction'])
        results['img_ir'] = mmcv.imflip(
            results['img_ir'], direction=results['flip_direction'])
        # flip image shape
        img_shape = results['img_rgb'].shape[:2]

        # flip bboxes
        if results.get('gt_bboxes', None) is not None:
            results['gt_bboxes'].flip_(img_shape, results['flip_direction'])

        # flip masks
        if results.get('gt_masks', None) is not None:
            results['gt_masks'] = results['gt_masks'].flip(
                results['flip_direction'])

        # flip segs
        if results.get('gt_seg_map', None) is not None:
            results['gt_seg_map'] = mmcv.imflip(
                results['gt_seg_map'], direction=results['flip_direction'])

        # record homography matrix for flip
        self._record_homography_matrix(results)





@TRANSFORMS.register_module()
class MSResize(Resize):
    def _resize_img(self, results: dict) -> None:
        """Resize images with ``results['scale']``."""

        if results.get('img_rgb', None) is not None and results.get('img_ir', None) is not None:
            if self.keep_ratio:
                img_rgb, scale_factor = mmcv.imrescale(
                    results['img_rgb'],
                    results['scale'],
                    interpolation=self.interpolation,
                    return_scale=True,
                    backend=self.backend)
                img_ir, scale_factor_ir = mmcv.imrescale(
                    results['img_ir'],
                    results['scale'],
                    interpolation=self.interpolation,
                    return_scale=True,
                    backend=self.backend)
                # the w_scale and h_scale has minor difference
                # a real fix should be done in the mmcv.imrescale in the future
                new_h, new_w = img_rgb.shape[:2]
                h, w = results['img_rgb'].shape[:2]
                w_scale = new_w / w
                h_scale = new_h / h
            else:
                img_rgb, w_scale, h_scale = mmcv.imresize(
                    results['img_rgb'],
                    results['scale'],
                    interpolation=self.interpolation,
                    return_scale=True,
                    backend=self.backend)
                img_ir, w_scale_ir, h_scale_ir = mmcv.imresize(
                    results['img_ir'],
                    results['scale'],
                    interpolation=self.interpolation,
                    return_scale=True,
                    backend=self.backend)
            results['img_rgb'] = img_rgb
            results['img_ir'] = img_ir
            results['img_shape'] = img_rgb.shape[:2]
            results['scale_factor'] = (w_scale, h_scale)
            results['keep_ratio'] = self.keep_ratio
            
    
    @autocast_box_type()
    def transform(self, results: dict) -> dict:
        """Transform function to resize images, bounding boxes and semantic
        segmentation map.

        Args:
            results (dict): Result dict from loading pipeline.
        Returns:
            dict: Resized results, 'img', 'gt_bboxes', 'gt_seg_map',
            'scale', 'scale_factor', 'height', 'width', and 'keep_ratio' keys
            are updated in result dict.
        """
        if self.scale:
            results['scale'] = self.scale
        else:
            img_shape = results['img_rgb'].shape[:2]
            results['scale'] = _scale_size(img_shape[::-1], self.scale_factor)
        self._resize_img(results)
        self._resize_bboxes(results)
        self._resize_masks(results)
        self._resize_seg(results)
        self._record_homography_matrix(results)
        return results





@TRANSFORMS.register_module()
class MSPhotoMetricDistortion(BaseTransform):
    """Apply photometric distortion to image sequentially, every transformation
    is applied with a probability of 0.5. The position of random contrast is in
    second or second to last.

    1. random brightness
    2. random contrast (mode 0)
    3. convert color from BGR to HSV
    4. random saturation
    5. random hue
    6. convert color from HSV to BGR
    7. random contrast (mode 1)
    8. randomly swap channels

    Required Keys:

    - img (np.uint8)

    Modified Keys:

    - img (np.float32)

    Args:
        brightness_delta (int): delta of brightness.
        contrast_range (sequence): range of contrast.
        saturation_range (sequence): range of saturation.
        hue_delta (int): delta of hue.
    """

    def __init__(self,
                 brightness_delta: int = 10,
                 contrast_range: Sequence[Number] = (0.5, 1.5),
                 saturation_range: Sequence[Number] = (0.5, 1.5),
                 hue_delta: int = 12.75,
                 swap_channels: bool = False,
                 clip_val: int = 255,
                 prob=0.5) -> None:
        self.brightness_delta = brightness_delta
        self.contrast_lower, self.contrast_upper = contrast_range
        self.saturation_lower, self.saturation_upper = saturation_range
        self.hue_delta = hue_delta
        self.prob = prob
        self.swap_channels = swap_channels
        self.clip_val = clip_val


    @cache_randomness
    def _random_flags(self) -> Sequence[Number]:
        mode = random.randint(2)
        brightness_flag = random.randint(2)
        contrast_flag = random.randint(2)
        saturation_flag = random.randint(2)
        hue_flag = random.randint(2)
        swap_flag = random.randint(2) if self.swap_channels else 0
        delta_value = random.uniform(-self.brightness_delta,
                                     self.brightness_delta)
        alpha_value = random.uniform(self.contrast_lower, self.contrast_upper)
        saturation_value = random.uniform(self.saturation_lower,
                                          self.saturation_upper)
        hue_value = random.uniform(-self.hue_delta, self.hue_delta)
        swap_value = random.permutation(3)

        return (mode, brightness_flag, contrast_flag, saturation_flag,
                hue_flag, swap_flag, delta_value, alpha_value,
                saturation_value, hue_value, swap_value)

    def transform(self, results: dict) -> dict:
        """Transform function to perform photometric distortion on images.

        Args:
            results (dict): Result dict from loading pipeline.

        Returns:
            dict: Result dict with images distorted.
        """
        if random.random() > self.prob:
            return results

        assert 'img_rgb' in results, '`img_rgb` is not found in results'
        assert 'img_ir' in results, '`img_ir` is not found in results'
        img_rgb = results['img_rgb']
        img_ir = results['img_ir']
        img_rgb = img_rgb.astype(np.float32)
        img_ir = img_ir.astype(np.float32)

        (mode, brightness_flag, contrast_flag, saturation_flag, hue_flag,
         swap_flag, delta_value, alpha_value, saturation_value, hue_value,
         swap_value) = self._random_flags()

        # random brightness
        if brightness_flag:
            img_rgb += delta_value
            img_ir += delta_value
            if self.clip_val > 0:
                img_rgb = img_rgb.clip(0, self.clip_val)
                img_ir = img_ir.clip(0, self.clip_val)


        # mode == 0 --> do random contrast first
        # mode == 1 --> do random contrast last
        if mode == 1:
            if contrast_flag:
                img_rgb *= alpha_value
                img_ir *= alpha_value
                if self.clip_val > 0:
                    img_rgb = img_rgb.clip(0, self.clip_val)
                    img_ir = img_ir.clip(0, self.clip_val)

        # convert color from BGR to HSV
        img_rgb = mmcv.bgr2hsv(img_rgb)
        img_ir = mmcv.bgr2hsv(img_ir)

        # random saturation
        if saturation_flag:
            img_rgb[..., 1] *= saturation_value
            img_ir[..., 1] *= saturation_value
            # For image(type=float32), after convert bgr to hsv by opencv,
            # valid saturation value range is [0, 1]
            if saturation_value > 1:
                img_rgb[..., 1] = img_rgb[..., 1].clip(0, 1)
                img_ir[..., 1] = img_ir[..., 1].clip(0, 1)

        # random hue
        if hue_flag:
            img_rgb[..., 0] += hue_value
            img_rgb[..., 0][img_rgb[..., 0] > 360] -= 360
            img_rgb[..., 0][img_rgb[..., 0] < 0] += 360
            img_ir[..., 0] += hue_value
            img_ir[..., 0][img_ir[..., 0] > 360] -= 360
            img_ir[..., 0][img_ir[..., 0] < 0] += 360

        # convert color from HSV to BGR
        img_rgb = mmcv.hsv2bgr(img_rgb)
        img_ir = mmcv.hsv2bgr(img_ir)

        # random contrast
        if mode == 0:
            if contrast_flag:
                img_rgb *= alpha_value
                img_ir *= alpha_value
                if self.clip_val > 0:
                    img_rgb = img_rgb.clip(0, self.clip_val)
                    img_ir = img_ir.clip(0, self.clip_val)

        # randomly swap channels
        if swap_flag:
            img_rgb = img_rgb[..., swap_value]
            img_ir = img_ir[..., swap_value]

        results['img_rgb'] = img_rgb
        results['img_ir'] = img_ir
        return results

    def __repr__(self) -> str:
        repr_str = self.__class__.__name__
        repr_str += f'(brightness_delta={self.brightness_delta}, '
        repr_str += 'contrast_range='
        repr_str += f'{(self.contrast_lower, self.contrast_upper)}, '
        repr_str += 'saturation_range='
        repr_str += f'{(self.saturation_lower, self.saturation_upper)}, '
        repr_str += f'hue_delta={self.hue_delta})'
        return repr_str




@TRANSFORMS.register_module()
class MSMinIoURandomCrop(BaseTransform):
    """Random crop the image & bboxes & masks & segmentation map, the cropped
    patches have minimum IoU requirement with original image & bboxes & masks.

    & segmentation map, the IoU threshold is randomly selected from min_ious.


    Required Keys:

    - img
    - img_shape
    - gt_bboxes (BaseBoxes[torch.float32]) (optional)
    - gt_bboxes_labels (np.int64) (optional)
    - gt_masks (BitmapMasks | PolygonMasks) (optional)
    - gt_ignore_flags (bool) (optional)
    - gt_seg_map (np.uint8) (optional)

    Modified Keys:

    - img
    - img_shape
    - gt_bboxes
    - gt_bboxes_labels
    - gt_masks
    - gt_ignore_flags
    - gt_seg_map


    Args:
        min_ious (Sequence[float]): minimum IoU threshold for all intersections
            with bounding boxes.
        min_crop_size (float): minimum crop's size (i.e. h,w := a*h, a*w,
        where a >= min_crop_size).
        bbox_clip_border (bool, optional): Whether clip the objects outside
            the border of the image. Defaults to True.
    """

    def __init__(self,
                 min_ious: Sequence[float] = (0.1, 0.3, 0.5, 0.7, 0.9),
                 min_crop_size: float = 0.3,
                 bbox_clip_border: bool = True) -> None:

        self.min_ious = min_ious
        self.sample_mode = (1, *min_ious, 0)
        self.min_crop_size = min_crop_size
        self.bbox_clip_border = bbox_clip_border

    @cache_randomness
    def _random_mode(self) -> Number:
        return random.choice(self.sample_mode)

    @autocast_box_type()
    def transform(self, results: dict) -> dict:
        """Transform function to crop images and bounding boxes with minimum
        IoU constraint.

        Args:
            results (dict): Result dict from loading pipeline.

        Returns:
            dict: Result dict with images and bounding boxes cropped, \
                'img_shape' key is updated.
        """
            
        assert 'img_rgb' in results, '`img_rgb` is not found in results'
        assert 'img_ir' in results, '`img_ir` is not found in results'
        assert 'gt_bboxes' in results, '`gt_bboxes` is not found in results'
        img_rgb = results['img_rgb']
        img_ir = results['img_ir']
        boxes = results['gt_bboxes']
        h, w, c = img_rgb.shape
        while True:
            mode = self._random_mode()
            self.mode = mode
            if mode == 1:
                return results

            min_iou = self.mode
            for i in range(50):
                new_w = random.uniform(self.min_crop_size * w, w)
                new_h = random.uniform(self.min_crop_size * h, h)

                # h / w in [0.5, 2]
                if new_h / new_w < 0.5 or new_h / new_w > 2:
                    continue

                left = random.uniform(w - new_w)
                top = random.uniform(h - new_h)

                patch = np.array(
                    (int(left), int(top), int(left + new_w), int(top + new_h)))
                # Line or point crop is not allowed
                if patch[2] == patch[0] or patch[3] == patch[1]:
                    continue
                overlaps = boxes.overlaps(
                    HorizontalBoxes(patch.reshape(-1, 4).astype(np.float32)),
                    boxes).numpy().reshape(-1)
                if len(overlaps) > 0 and overlaps.min() < min_iou:
                    continue

                # center of boxes should inside the crop img
                # only adjust boxes and instance masks when the gt is not empty
                if len(overlaps) > 0:
                    # adjust boxes
                    def is_center_of_bboxes_in_patch(boxes, patch):
                        centers = boxes.centers.numpy()
                        mask = ((centers[:, 0] > patch[0]) *
                                (centers[:, 1] > patch[1]) *
                                (centers[:, 0] < patch[2]) *
                                (centers[:, 1] < patch[3]))
                        return mask

                    mask = is_center_of_bboxes_in_patch(boxes, patch)
                    if not mask.any():
                        continue
                    if results.get('gt_bboxes', None) is not None:
                        boxes = results['gt_bboxes']
                        mask = is_center_of_bboxes_in_patch(boxes, patch)
                        boxes = boxes[mask]
                        boxes.translate_([-patch[0], -patch[1]])
                        if self.bbox_clip_border:
                            boxes.clip_(
                                [patch[3] - patch[1], patch[2] - patch[0]])
                        results['gt_bboxes'] = boxes

                        # ignore_flags
                        if results.get('gt_ignore_flags', None) is not None:
                            results['gt_ignore_flags'] = \
                                results['gt_ignore_flags'][mask]

                        # labels
                        if results.get('gt_bboxes_labels', None) is not None:
                            results['gt_bboxes_labels'] = results[
                                'gt_bboxes_labels'][mask]

                        # mask fields
                        if results.get('gt_masks', None) is not None:
                            results['gt_masks'] = results['gt_masks'][
                                mask.nonzero()[0]].crop(patch)
                # adjust the img no matter whether the gt is empty before crop
                img_rgb = img_rgb[patch[1]:patch[3], patch[0]:patch[2]]
                img_ir = img_ir[patch[1]:patch[3], patch[0]:patch[2]]
                results['img_rgb'] = img_rgb
                results['img_ir'] = img_ir
                results['img_shape'] = img_rgb.shape[:2]

                # seg fields
                if results.get('gt_seg_map', None) is not None:
                    results['gt_seg_map'] = results['gt_seg_map'][
                        patch[1]:patch[3], patch[0]:patch[2]]
                return results

    def __repr__(self) -> str:
        repr_str = self.__class__.__name__
        repr_str += f'(min_ious={self.min_ious}, '
        repr_str += f'min_crop_size={self.min_crop_size}, '
        repr_str += f'bbox_clip_border={self.bbox_clip_border})'
        return repr_str
    

@TRANSFORMS.register_module()
class MSExpand(BaseTransform):
    """Random expand the image & bboxes & masks & segmentation map.

    Randomly place the original image on a canvas of ``ratio`` x original image
    size filled with mean values. The ratio is in the range of ratio_range.

    Required Keys:

    - img
    - img_shape
    - gt_bboxes (BaseBoxes[torch.float32]) (optional)
    - gt_masks (BitmapMasks | PolygonMasks) (optional)
    - gt_seg_map (np.uint8) (optional)

    Modified Keys:

    - img
    - img_shape
    - gt_bboxes
    - gt_masks
    - gt_seg_map


    Args:
        mean (sequence): mean value of dataset.
        to_rgb (bool): if need to convert the order of mean to align with RGB.
        ratio_range (sequence)): range of expand ratio.
        seg_ignore_label (int): label of ignore segmentation map.
        prob (float): probability of applying this transformation
    """

    def __init__(self,
                 mean: Sequence[Number] = (0, 0, 0),
                 to_rgb: bool = True,
                 ratio_range: Sequence[Number] = (1, 4),
                 seg_ignore_label: int = None,
                 prob: float = 0.5) -> None:
        self.to_rgb = to_rgb
        self.ratio_range = ratio_range
        if to_rgb:
            self.mean = mean[::-1]
        else:
            self.mean = mean
        self.min_ratio, self.max_ratio = ratio_range
        self.seg_ignore_label = seg_ignore_label
        self.prob = prob
    @cache_randomness
    def _random_prob(self) -> float:
        return random.uniform(0, 1)

    @cache_randomness
    def _random_ratio(self) -> float:
        return random.uniform(self.min_ratio, self.max_ratio)

    @cache_randomness
    def _random_left_top(self, ratio: float, h: int,
                         w: int) -> Tuple[int, int]:
        left = int(random.uniform(0, w * ratio - w))
        top = int(random.uniform(0, h * ratio - h))
        return left, top

    @autocast_box_type()
    def transform(self, results: dict) -> dict:
        """Transform function to expand images, bounding boxes, masks,
        segmentation map.

        Args:
            results (dict): Result dict from loading pipeline.

        Returns:
            dict: Result dict with images, bounding boxes, masks, segmentation
                map expanded.
        """
        if self._random_prob() > self.prob:
            return results
        assert 'img_rgb' in results, '`img_rgb` is not found in results'
        assert 'img_ir' in results, '`img_ir` is not found in results'
        img_rgb = results['img_rgb']
        img_ir = results['img_ir']
        h, w, c = img_rgb.shape
        ratio = self._random_ratio()
        # speedup expand when meets large image
        if np.all(self.mean == self.mean[0]):
            expand_img_rgb = np.empty((int(h * ratio), int(w * ratio), c),
                                  img_rgb.dtype)
            expand_img_ir = np.empty((int(h * ratio), int(w * ratio), c),
                                  img_ir.dtype)
            expand_img_rgb.fill(self.mean[0])
            expand_img_ir.fill(self.mean[0])
        else:
            expand_img_rgb = np.full((int(h * ratio), int(w * ratio), c),
                                 self.mean,
                                 dtype=img_rgb.dtype)
            expand_img_ir = np.full((int(h * ratio), int(w * ratio), c),
                                 self.mean,
                                 dtype=img_ir.dtype)
        left, top = self._random_left_top(ratio, h, w)
        expand_img_rgb[top:top + h, left:left + w] = img_rgb
        expand_img_ir[top:top + h, left:left + w] = img_ir
        results['img_rgb'] = expand_img_rgb
        results['img_ir'] = expand_img_ir
        results['img_shape'] = expand_img_rgb.shape[:2]

        # expand bboxes
        if results.get('gt_bboxes', None) is not None:
            results['gt_bboxes'].translate_([left, top])

        # expand masks
        if results.get('gt_masks', None) is not None:
            results['gt_masks'] = results['gt_masks'].expand(
                int(h * ratio), int(w * ratio), top, left)

        # expand segmentation map
        if results.get('gt_seg_map', None) is not None:
            gt_seg = results['gt_seg_map']
            expand_gt_seg = np.full((int(h * ratio), int(w * ratio)),
                                    self.seg_ignore_label,
                                    dtype=gt_seg.dtype)
            expand_gt_seg[top:top + h, left:left + w] = gt_seg
            results['gt_seg_map'] = expand_gt_seg

        return results

    def __repr__(self) -> str:
        repr_str = self.__class__.__name__
        repr_str += f'(mean={self.mean}, to_rgb={self.to_rgb}, '
        repr_str += f'ratio_range={self.ratio_range}, '
        repr_str += f'seg_ignore_label={self.seg_ignore_label}, '
        repr_str += f'prob={self.prob})'
        return repr_str



def _fixed_scale_size(
    size: Tuple[int, int],
    scale: Union[float, int, tuple],
) -> Tuple[int, int]:
    """Rescale a size by a ratio.

    Args:
        size (tuple[int]): (w, h).
        scale (float | tuple(float)): Scaling factor.

    Returns:
        tuple[int]: scaled size.
    """
    if isinstance(scale, (float, int)):
        scale = (scale, scale)
    w, h = size
    # don't need o.5 offset
    return int(w * float(scale[0])), int(h * float(scale[1]))


def rescale_size(old_size: tuple,
                 scale: Union[float, int, tuple],
                 return_scale: bool = False) -> tuple:
    """Calculate the new size to be rescaled to.

    Args:
        old_size (tuple[int]): The old size (w, h) of image.
        scale (float | tuple[int]): The scaling factor or maximum size.
            If it is a float number, then the image will be rescaled by this
            factor, else if it is a tuple of 2 integers, then the image will
            be rescaled as large as possible within the scale.
        return_scale (bool): Whether to return the scaling factor besides the
            rescaled image size.

    Returns:
        tuple[int]: The new rescaled image size.
    """
    w, h = old_size
    if isinstance(scale, (float, int)):
        if scale <= 0:
            raise ValueError(f'Invalid scale {scale}, must be positive.')
        scale_factor = scale
    elif isinstance(scale, tuple):
        max_long_edge = max(scale)
        max_short_edge = min(scale)
        scale_factor = min(max_long_edge / max(h, w),
                           max_short_edge / min(h, w))
    else:
        raise TypeError(
            f'Scale must be a number or tuple of int, but got {type(scale)}')
    # only change this
    new_size = _fixed_scale_size((w, h), scale_factor)

    if return_scale:
        return new_size, scale_factor
    else:
        return new_size
    

    
def imrescale(
    img: np.ndarray,
    scale: Union[float, Tuple[int, int]],
    return_scale: bool = False,
    interpolation: str = 'bilinear',
    backend: Optional[str] = None
) -> Union[np.ndarray, Tuple[np.ndarray, float]]:
    """Resize image while keeping the aspect ratio.

    Args:
        img (ndarray): The input image.
        scale (float | tuple[int]): The scaling factor or maximum size.
            If it is a float number, then the image will be rescaled by this
            factor, else if it is a tuple of 2 integers, then the image will
            be rescaled as large as possible within the scale.
        return_scale (bool): Whether to return the scaling factor besides the
            rescaled image.
        interpolation (str): Same as :func:`resize`.
        backend (str | None): Same as :func:`resize`.

    Returns:
        ndarray: The rescaled image.
    """
    h, w = img.shape[:2]
    new_size, scale_factor = rescale_size((w, h), scale, return_scale=True)
    rescaled_img = imresize(
        img, new_size, interpolation=interpolation, backend=backend)
    if return_scale:
        return rescaled_img, scale_factor
    else:
        return rescaled_img


@TRANSFORMS.register_module()
class MSFixScaleResize(Resize):
    """Compared to Resize, FixScaleResize fixes the scaling issue when
    `keep_ratio=true`."""

    def _resize_img(self, results):
        """Resize images with ``results['scale']``."""
        if results.get('img_rgb', None) is not None and results.get('img_ir', None) is not None:
            if self.keep_ratio:
                img_rgb, scale_factor = imrescale(
                    results['img_rgb'],
                    results['scale'],
                    interpolation=self.interpolation,
                    return_scale=True,
                    backend=self.backend)
                img_ir, _ = imrescale(
                    results['img_ir'],
                    results['scale'],
                    interpolation=self.interpolation,
                    return_scale=True,
                    backend=self.backend)
                new_h, new_w = img_rgb.shape[:2]
                h, w = results['img_rgb'].shape[:2]
                w_scale = new_w / w
                h_scale = new_h / h
            else:
                img_rgb, w_scale, h_scale = mmcv.imresize(
                    results['img_rgb'],
                    results['scale'],
                    interpolation=self.interpolation,
                    return_scale=True,
                    backend=self.backend)
                img_ir, _, _ = mmcv.imresize(
                    results['img_ir'],
                    results['scale'],
                    interpolation=self.interpolation,
                    return_scale=True,
                    backend=self.backend)
            results['img_ir'] = img_ir
            results['img_rgb'] = img_rgb
            results['img_shape'] = img_rgb.shape[:2]
            results['scale_factor'] = (w_scale, h_scale)
            results['keep_ratio'] = self.keep_ratio



@TRANSFORMS.register_module()
class MSMosaic(MMDET_Mosaic):
   def transform(self, results: dict) -> dict:
           """Mosaic transform function.
   
           Args:
               results (dict): Result dict.
   
           Returns:
               dict: Updated result dict.
           """
           if random.uniform(0, 1) > self.prob:
               return results
   
           assert 'mix_results' in results
           mosaic_bboxes = []
           mosaic_bboxes_labels = []
           mosaic_ignore_flags = []
           if len(results['img_rgb'].shape) == 3:
               mosaic_img = np.full(
                   (int(self.img_scale[1] * 2), int(self.img_scale[0] * 2), 3),
                   self.pad_val,
                   dtype=results['img_rgb'].dtype)
               mosaic_img_ir = np.full(
                   (int(self.img_scale[1] * 2), int(self.img_scale[0] * 2), 3),
                   self.pad_val,
                   dtype=results['img_ir'].dtype)
           else:
               mosaic_img = np.full(
                   (int(self.img_scale[1] * 2), int(self.img_scale[0] * 2)),
                   self.pad_val,
                   dtype=results['img_rgb'].dtype)
               mosaic_img_ir = np.full(
                   (int(self.img_scale[1] * 2), int(self.img_scale[0] * 2)),
                   self.pad_val,
                   dtype=results['img_ir'].dtype)
   
           # mosaic center x, y
           center_x = int(
               random.uniform(*self.center_ratio_range) * self.img_scale[0])
           center_y = int(
               random.uniform(*self.center_ratio_range) * self.img_scale[1])
           center_position = (center_x, center_y)
   
           loc_strs = ('top_left', 'top_right', 'bottom_left', 'bottom_right')
           for i, loc in enumerate(loc_strs):
               if loc == 'top_left':
                   results_patch = copy.deepcopy(results)
               else:
                   results_patch = copy.deepcopy(results['mix_results'][i - 1])
   
               img_i = results_patch['img_rgb']
               img_i_ir = results_patch['img_ir']
               h_i, w_i = img_i.shape[:2]
               # keep_ratio resize
               scale_ratio_i = min(self.img_scale[1] / h_i,
                                   self.img_scale[0] / w_i)
               img_i = mmcv.imresize(
                   img_i, (int(w_i * scale_ratio_i), int(h_i * scale_ratio_i)))
               img_i_ir = mmcv.imresize(
                   img_i_ir, (int(w_i * scale_ratio_i), int(h_i * scale_ratio_i)))
   
               # compute the combine parameters
               paste_coord, crop_coord = self._mosaic_combine(
                   loc, center_position, img_i.shape[:2][::-1])
               x1_p, y1_p, x2_p, y2_p = paste_coord
               x1_c, y1_c, x2_c, y2_c = crop_coord
   
               # crop and paste image
               mosaic_img[y1_p:y2_p, x1_p:x2_p] = img_i[y1_c:y2_c, x1_c:x2_c]
               mosaic_img_ir[y1_p:y2_p, x1_p:x2_p] = img_i_ir[y1_c:y2_c, x1_c:x2_c]
   
               # adjust coordinate
               gt_bboxes_i = results_patch['gt_bboxes']
               gt_bboxes_labels_i = results_patch['gt_bboxes_labels']
               gt_ignore_flags_i = results_patch['gt_ignore_flags']
   
               padw = x1_p - x1_c
               padh = y1_p - y1_c
               gt_bboxes_i.rescale_([scale_ratio_i, scale_ratio_i])
               gt_bboxes_i.translate_([padw, padh])
               mosaic_bboxes.append(gt_bboxes_i)
               mosaic_bboxes_labels.append(gt_bboxes_labels_i)
               mosaic_ignore_flags.append(gt_ignore_flags_i)
   
           mosaic_bboxes = mosaic_bboxes[0].cat(mosaic_bboxes, 0)
           mosaic_bboxes_labels = np.concatenate(mosaic_bboxes_labels, 0)
           mosaic_ignore_flags = np.concatenate(mosaic_ignore_flags, 0)
   
           if self.bbox_clip_border:
               mosaic_bboxes.clip_([2 * self.img_scale[1], 2 * self.img_scale[0]])
           # remove outside bboxes
           inside_inds = mosaic_bboxes.is_inside(
               [2 * self.img_scale[1], 2 * self.img_scale[0]]).numpy()
           mosaic_bboxes = mosaic_bboxes[inside_inds]
           mosaic_bboxes_labels = mosaic_bboxes_labels[inside_inds]
           mosaic_ignore_flags = mosaic_ignore_flags[inside_inds]
   
           results['img_rgb'] = mosaic_img
           results['img_ir'] = mosaic_img_ir
           results['img_shape'] = mosaic_img.shape[:2]
           results['gt_bboxes'] = mosaic_bboxes
           results['gt_bboxes_labels'] = mosaic_bboxes_labels
           results['gt_ignore_flags'] = mosaic_ignore_flags
           return results


@TRANSFORMS.register_module()
class MSRandomAffine(MMDET_RandomAffine):
    def __init__(self, center=None, **kwargs):
        super().__init__(**kwargs)
        self.center = center
    @cache_randomness
    def _get_random_homography_matrix(self, height, width, center=None):
            # Rotation
            rotation_degree = random.uniform(-self.max_rotate_degree,
                                             self.max_rotate_degree)
            rotation_matrix = self._get_rotation_matrix(rotation_degree)
    
            # Scaling
            scaling_ratio = random.uniform(self.scaling_ratio_range[0],
                                           self.scaling_ratio_range[1])
            scaling_matrix = self._get_scaling_matrix(scaling_ratio)
    
            # Shear
            x_degree = random.uniform(-self.max_shear_degree,
                                      self.max_shear_degree)
            y_degree = random.uniform(-self.max_shear_degree,
                                      self.max_shear_degree)
            shear_matrix = self._get_shear_matrix(x_degree, y_degree)
    
            # Translation
            trans_x = random.uniform(-self.max_translate_ratio,
                                     self.max_translate_ratio) * width
            trans_y = random.uniform(-self.max_translate_ratio,
                                     self.max_translate_ratio) * height
            translate_matrix = self._get_translation_matrix(trans_x, trans_y)

            center_matrix = np.array(
            [[1, 0., center[0]], [0., 1, center[1]], [0., 0., 1.]],
            dtype=np.float32)
            center_matrix_inv = np.array(
            [[1, 0., -center[0]], [0., 1, -center[1]], [0., 0., 1.]],
            dtype=np.float32)
    
            warp_matrix = (
                translate_matrix @ center_matrix @ shear_matrix @ rotation_matrix 
                @ scaling_matrix @ center_matrix_inv)
            return warp_matrix
    
    @autocast_box_type()
    def transform(self, results: dict) -> dict:
            img = results['img_rgb']
            img_ir = results['img_ir']
            height = img.shape[0] + self.border[1] * 2
            width = img.shape[1] + self.border[0] * 2
            center = self.center if self.center is not None else (width / 2, height / 2)
            warp_matrix = self._get_random_homography_matrix(height, width, center)
    
            img = cv2.warpPerspective(
                img,
                warp_matrix,
                dsize=(width, height),
                borderValue=self.border_val)
            img_ir = cv2.warpPerspective(
                img_ir,
                warp_matrix,
                dsize=(width, height),
                borderValue=self.border_val)
            results['img_rgb'] = img
            results['img_ir'] = img_ir
            results['img_shape'] = img.shape[:2]
    
            bboxes = results['gt_bboxes']
            num_bboxes = len(bboxes)
            if num_bboxes:
                bboxes.project_(warp_matrix)
                if self.bbox_clip_border:
                    bboxes.clip_([height, width])
                # remove outside bbox
                valid_index = bboxes.is_inside([height, width]).numpy()
                results['gt_bboxes'] = bboxes[valid_index]
                results['gt_bboxes_labels'] = results['gt_bboxes_labels'][
                    valid_index]
                results['gt_ignore_flags'] = results['gt_ignore_flags'][
                    valid_index]
    
                if 'gt_masks' in results:
                    raise NotImplementedError('RandomAffine only supports bbox.')
            return results