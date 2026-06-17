from __future__ import annotations

import itertools
import json
import random
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from .transforms import normalize_nonzero, weak_augment


class SemiSupervisedNPZDataset(Dataset):
    """Dataset for preprocessed 3D volumes stored as NPZ files.

    Expected NPZ keys:
    - image: float array shaped D,H,W or H,W,D
    - label: optional integer mask with the same spatial shape
    """

    def __init__(
        self,
        manifest_path: str | Path,
        split: str,
        patch_size: tuple[int, int, int] = (96, 96, 96),
        training: bool = True,
        normalize: bool = True,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if split not in manifest:
            raise KeyError(f"Split '{split}' not found in {self.manifest_path}")
        self.items = manifest[split]
        self.split = split
        self.patch_size = patch_size
        self.training = training
        self.normalize = normalize

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str | bool]:
        item = self.items[index]
        path = Path(item["image"])
        arr = np.load(path)
        image = arr["image"].astype(np.float32)
        label = arr["label"].astype(np.int64) if "label" in arr.files else None

        if self.normalize:
            image = normalize_nonzero(image)
        image, label = weak_augment(image, label, self.patch_size, self.training)

        image_t = torch.from_numpy(image[None]).float()
        if label is None:
            label_t = torch.full(self.patch_size, -1, dtype=torch.long)
            has_label = False
        else:
            label_t = torch.from_numpy(label).long()
            has_label = bool(item.get("labeled", True))
        return {
            "image": image_t,
            "label": label_t,
            "has_label": torch.tensor(has_label, dtype=torch.bool),
            "case": item.get("case", path.stem),
        }


class TwoStreamBatchSampler(Sampler[list[int]]):
    """Iterate labeled and unlabeled indices in each batch.

    This follows the common SSMIS training pattern used by V-Net based
    mean-teacher codebases.
    """

    def __init__(
        self,
        labeled_indices: list[int],
        unlabeled_indices: list[int],
        batch_size: int,
        labeled_batch_size: int,
    ) -> None:
        if labeled_batch_size > batch_size:
            raise ValueError("labeled_batch_size must be <= batch_size")
        self.labeled_indices = labeled_indices
        self.unlabeled_indices = unlabeled_indices
        self.batch_size = batch_size
        self.labeled_batch_size = labeled_batch_size
        self.unlabeled_batch_size = batch_size - labeled_batch_size

    def __iter__(self) -> Iterator[list[int]]:
        labeled_iter = self._iterate_once(self.labeled_indices)
        unlabeled_iter = self._iterate_eternally(self.unlabeled_indices)
        for labeled_batch in self._grouper(labeled_iter, self.labeled_batch_size):
            unlabeled_batch = next(self._grouper(unlabeled_iter, self.unlabeled_batch_size))
            yield list(labeled_batch) + list(unlabeled_batch)

    def __len__(self) -> int:
        return len(self.labeled_indices) // self.labeled_batch_size

    @staticmethod
    def _iterate_once(indices: list[int]) -> list[int]:
        return random.sample(indices, len(indices))

    @staticmethod
    def _iterate_eternally(indices: list[int]) -> Iterator[int]:
        while True:
            yield from random.sample(indices, len(indices))

    @staticmethod
    def _grouper(iterable, n: int):
        args = [iter(iterable)] * n
        return zip(*args)


def labeled_unlabeled_indices(dataset: SemiSupervisedNPZDataset) -> tuple[list[int], list[int]]:
    labeled, unlabeled = [], []
    for i, item in enumerate(dataset.items):
        if item.get("labeled", False):
            labeled.append(i)
        else:
            unlabeled.append(i)
    return labeled, unlabeled
