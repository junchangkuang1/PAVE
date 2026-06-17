from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt


def dice_score(pred: np.ndarray, target: np.ndarray, cls: int = 1, eps: float = 1e-6) -> float:
    pred_c = pred == cls
    target_c = target == cls
    inter = np.logical_and(pred_c, target_c).sum()
    return float((2.0 * inter + eps) / (pred_c.sum() + target_c.sum() + eps))


def jaccard_score(pred: np.ndarray, target: np.ndarray, cls: int = 1, eps: float = 1e-6) -> float:
    pred_c = pred == cls
    target_c = target == cls
    inter = np.logical_and(pred_c, target_c).sum()
    union = np.logical_or(pred_c, target_c).sum()
    return float((inter + eps) / (union + eps))


def hd95(pred: np.ndarray, target: np.ndarray, spacing: tuple[float, float, float] | None = None, cls: int = 1) -> float:
    spacing = spacing or (1.0, 1.0, 1.0)
    pred_c = pred == cls
    target_c = target == cls
    if pred_c.sum() == 0 or target_c.sum() == 0:
        return float("inf")
    pred_border = np.logical_xor(pred_c, binary_erosion(pred_c))
    target_border = np.logical_xor(target_c, binary_erosion(target_c))
    dt_pred = distance_transform_edt(~pred_border, sampling=spacing)
    dt_target = distance_transform_edt(~target_border, sampling=spacing)
    distances = np.concatenate([dt_pred[target_border], dt_target[pred_border]])
    return float(np.percentile(distances, 95))
