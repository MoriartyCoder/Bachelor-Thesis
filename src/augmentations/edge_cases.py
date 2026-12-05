"""Section "edge_cases" of the augmentation config: augmentations for difficult detection cases.

`TRANSFORMS` is the registry of the names allowed in the `edge_cases:` section of a run config.

* zoom_out (tiny targets / scale variation, attributes TS/SV of Anti-UAV410 and SIZE/SV of CST):
  SSD's "zoom out" (Liu et al., "SSD: Single Shot MultiBox Detector", ECCV 2016, Sec. 3.6, "Data
  augmentation for small object accuracy"): the image is placed at a random position on a canvas up to
  `max_ratio` times its side length (SSD: 4, i.e. 16x the area), filled with the mean grey value, and the
  canvas is resized back to the frame size. All targets shrink by the same factor, which creates more
  small training targets (SSD: +2-3 % mAP, mostly on small objects). See `ZoomOut`.
* occlusion (attribute OC of both datasets): object-aware Random Erasing (Zhong et al., "Random Erasing
  Data Augmentation", AAAI 2020, ORE: a rectangle inside each bounding box is erased), with
  Albumentations' ConstrainedCoarseDropout in box mode. A box keeps its label unless less than
  `augmentation.bbox.min_visibility` of it stays visible; then it is dropped.

Both work on grayscale uint8 HxW frames (augmentations/uint8.py) and use the Compose's random state.
"""
from __future__ import annotations

from functools import partial
from typing import Any, Callable

import albumentations as A
import cv2
import numpy as np
from albumentations.core.type_definitions import Targets

from augmentations.uint8 import check_gray_uint8
from config import TRAIN_MEAN


class ZoomOut(A.DualTransform):
    """SSD zoom-out (Liu et al. 2016, Sec. 3.6): random placement on a larger mean-filled canvas, then
    resize back to the frame size.

    Paper -> implementation:
    * canvas side ratio r ~ U[1, max_ratio], the same for width and height (the aspect ratio stays, so
      the result fits the 640x512 frame again). SSD: up to 16x the area = `max_ratio` 4.
    * canvas filled with the mean (SSD: "filled with mean values"): `fill`, default the mean grey value of
      the training data (config.TRAIN_MEAN, 82).
    * SSD follows the zoom-out with its random crop ("zoom in"). Here only the zoom-out runs, because the
      frame size is fixed and Ultralytics' crops/mosaic are off.
    * The canvas is resized with INTER_AREA (averaging, no aliasing). Boxes are scaled exactly:
      x' = (x + left) / r.
    * The HUD band at the top of many frames shrinks with the image (the whole frame is placed).

    Args:
        max_ratio: largest canvas side as a multiple of the frame side (>= 1).
        fill: grey value of the canvas (0..255); None = config.TRAIN_MEAN.
    """

    _targets = (Targets.IMAGE, Targets.BBOXES)

    def __init__(self, max_ratio: float = 4.0, fill: float | None = None, p: float = 0.5):
        super().__init__(p=p)
        if max_ratio < 1.0:
            raise ValueError(f"zoom_out: max_ratio must be >= 1, got {max_ratio}")
        fill = TRAIN_MEAN if fill is None else fill
        if not 0 <= fill <= 255:
            raise ValueError(f"zoom_out: fill must be a grey value in [0, 255], got {fill}")
        self.max_ratio = float(max_ratio)
        self.fill = int(round(fill))

    def get_transform_init_args_names(self) -> tuple[str, ...]:
        return ("max_ratio", "fill")

    def get_params_dependent_on_data(self, params: dict[str, Any], data: dict[str, Any]) -> dict[str, Any]:
        H, W = data["image"].shape[:2]
        r = self.py_random.uniform(1.0, self.max_ratio)
        cw, ch = max(W, round(r * W)), max(H, round(r * H))
        return {"canvas": (cw, ch),
                "offset": (self.py_random.randint(0, cw - W), self.py_random.randint(0, ch - H))}

    def apply(self, img: np.ndarray, canvas: tuple[int, int], offset: tuple[int, int], **params: Any) -> np.ndarray:
        check_gray_uint8(img)
        H, W = img.shape
        (cw, ch), (x0, y0) = canvas, offset
        if (cw, ch) == (W, H):
            return img
        out = np.full((ch, cw), self.fill, dtype=np.uint8)
        out[y0:y0 + H, x0:x0 + W] = img
        return cv2.resize(out, (W, H), interpolation=cv2.INTER_AREA)

    def apply_to_bboxes(self, bboxes: np.ndarray, canvas: tuple[int, int], offset: tuple[int, int],
                        **params: Any) -> np.ndarray:
        # Albumentations' internal format: normalized x_min, y_min, x_max, y_max (+ label columns).
        if not len(bboxes):
            return bboxes
        H, W = params["shape"][:2]
        (cw, ch), (x0, y0) = canvas, offset
        out = bboxes.copy()
        out[:, [0, 2]] = (bboxes[:, [0, 2]] * W + x0) / cw
        out[:, [1, 3]] = (bboxes[:, [1, 3]] * H + y0) / ch
        return out


# Name in the `edge_cases:` section -> factory(p=..., **params) -> transform
TRANSFORMS: dict[str, Callable[..., A.BasicTransform]] = {
    "zoom_out": ZoomOut,
    # Holes only inside the boxes of class 0 (uav, the only class); parameters are Albumentations' own:
    # num_holes_range, hole_height_range / hole_width_range (fraction of the box), fill.
    "occlusion": partial(A.ConstrainedCoarseDropout, bbox_labels=[0]),
}
