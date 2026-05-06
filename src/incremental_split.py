"""Per-seed shuffled class-incremental partition.

Faithful to upstream get_incremental_data.py:incremental_data, rewritten with
NumPy fancy indexing instead of Python loops.
"""
from __future__ import annotations

from dataclasses import dataclass
import random
from typing import List

import numpy as np


@dataclass
class IncrementalSplit:
    train_features: List[np.ndarray]
    train_labels: List[np.ndarray]
    test_features: List[np.ndarray]
    test_labels: List[np.ndarray]
    class_order: np.ndarray
    classes_per_increment: int

    @property
    def num_increments(self) -> int:
        return len(self.train_features)


def make_incremental_split(
    train_x: np.ndarray,
    train_y: np.ndarray,
    test_x: np.ndarray,
    test_y: np.ndarray,
    full_classes: int,
    classes_per_increment: int,
    seed: int,
) -> IncrementalSplit:
    """Reorder classes by `seed`, then chunk into K-class increments.

    The label space is *remapped* such that increment 0 contains class indices
    [0, K), increment 1 contains [K, 2K), etc. This matches upstream main_file.py
    which assumes y_train[i] - increment * total_classes >= 0.
    """
    rng = random.Random(seed)
    perm = list(range(full_classes))
    rng.shuffle(perm)
    perm_arr = np.asarray(perm, dtype=np.int64)
    inv = np.empty_like(perm_arr)
    inv[perm_arr] = np.arange(full_classes)

    new_train_y = inv[train_y]
    new_test_y = inv[test_y]

    n_increments = full_classes // classes_per_increment
    train_feats: list[np.ndarray] = []
    train_lbls: list[np.ndarray] = []
    test_feats: list[np.ndarray] = []
    test_lbls: list[np.ndarray] = []

    for i in range(n_increments):
        lo = i * classes_per_increment
        hi = lo + classes_per_increment
        tr_mask = (new_train_y >= lo) & (new_train_y < hi)
        te_mask = (new_test_y >= lo) & (new_test_y < hi)
        train_feats.append(train_x[tr_mask])
        train_lbls.append(new_train_y[tr_mask])
        test_feats.append(test_x[te_mask])
        test_lbls.append(new_test_y[te_mask])

    return IncrementalSplit(
        train_features=train_feats,
        train_labels=train_lbls,
        test_features=test_feats,
        test_labels=test_lbls,
        class_order=perm_arr,
        classes_per_increment=classes_per_increment,
    )
