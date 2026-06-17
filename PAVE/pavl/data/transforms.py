from __future__ import annotations

import random

import numpy as np


def normalize_nonzero(image: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    mask = image != 0
    if mask.any():
        mean = image[mask].mean()
        std = image[mask].std()
    else:
        mean = image.mean()
        std = image.std()
    return ((image - mean) / (std + eps)).astype(np.float32)


def center_crop_or_pad(image: np.ndarray, shape: tuple[int, int, int], value: float = 0) -> np.ndarray:
    out = np.full(shape, value, dtype=image.dtype)
    src_slices = []
    dst_slices = []
    for dim, target in zip(image.shape[-3:], shape):
        if dim >= target:
            start = (dim - target) // 2
            src_slices.append(slice(start, start + target))
            dst_slices.append(slice(0, target))
        else:
            start = (target - dim) // 2
            src_slices.append(slice(0, dim))
            dst_slices.append(slice(start, start + dim))
    out[tuple(dst_slices)] = image[tuple(src_slices)]
    return out


def random_crop_pair(
    image: np.ndarray,
    label: np.ndarray | None,
    patch_size: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray | None]:
    if any(s < p for s, p in zip(image.shape[-3:], patch_size)):
        image = center_crop_or_pad(image, patch_size, 0)
        if label is not None:
            label = center_crop_or_pad(label, patch_size, 0)
        return image, label

    starts = [random.randint(0, s - p) for s, p in zip(image.shape[-3:], patch_size)]
    slices = tuple(slice(st, st + p) for st, p in zip(starts, patch_size))
    image = image[slices]
    if label is not None:
        label = label[slices]
    return image, label


def random_flip_pair(image: np.ndarray, label: np.ndarray | None, p: float = 0.5) -> tuple[np.ndarray, np.ndarray | None]:
    for axis in range(3):
        if random.random() < p:
            image = np.flip(image, axis=axis).copy()
            if label is not None:
                label = np.flip(label, axis=axis).copy()
    return image, label


def weak_augment(
    image: np.ndarray,
    label: np.ndarray | None,
    patch_size: tuple[int, int, int],
    training: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    if training:
        image, label = random_crop_pair(image, label, patch_size)
        image, label = random_flip_pair(image, label)
    else:
        image = center_crop_or_pad(image, patch_size, 0)
        if label is not None:
            label = center_crop_or_pad(label, patch_size, 0)
    return image, label
