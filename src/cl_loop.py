"""CBCL-PR class-incremental learning loop.

Faithful to upstream main_file.py:main but cleanly factored, with per-increment
state externalized for snapshotting + reproducibility.

For each increment i:
  1. cluster the new K classes' features into per-class centroids + covariances
  2. for every previous cluster, draw `count` pseudo-features from
     N(centroid, diag(cov))
  3. concat pseudo-features (old) + real features (new) into the training set
  4. train a fresh nn.Linear((D, (i+1)*K)) for 25 epochs SGD
  5. evaluate on the cumulative test set
  6. record accuracy
"""
from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import List

import numpy as np

from .clustering import ClassClusters, cluster_classes, replay_samples
from .classifier import train_head
from .incremental_split import IncrementalSplit


@dataclass
class IncrementResult:
    increment: int
    classes_seen: int
    train_n: int
    test_n: int
    accuracy: float
    train_time_s: float


@dataclass
class RunResult:
    seed: int
    config_name: str
    increments: list[IncrementResult] = field(default_factory=list)


def run_cl(
    split: IncrementalSplit,
    distance_threshold: float,
    seed: int,
    num_epochs: int = 25,
    batch_size: int = 64,
    lr: float = 0.01,
    momentum: float = 0.9,
    weight_decay: float = 5e-4,
    device: str = "cpu",
    config_name: str = "",
    log: bool = True,
) -> RunResult:
    rng = np.random.default_rng(seed)
    K = split.classes_per_increment
    all_clusters: List[ClassClusters] = []
    cum_test_x_chunks: list[np.ndarray] = []
    cum_test_y_chunks: list[np.ndarray] = []

    result = RunResult(seed=seed, config_name=config_name)

    for i in range(split.num_increments):
        lo = i * K
        hi = lo + K

        new_clusters = cluster_classes(
            train_features=split.train_features[i],
            train_labels=split.train_labels[i],
            classes_in_increment=list(range(lo, hi)),
            distance_threshold=distance_threshold,
            diag_covariances=True,
        )
        all_clusters.extend(new_clusters)

        if i == 0:
            x_train = split.train_features[i]
            y_train = split.train_labels[i]
        else:
            old_x, old_y = replay_samples(all_clusters[:lo], rng)
            x_train = np.concatenate([old_x, split.train_features[i]], axis=0)
            y_train = np.concatenate([old_y, split.train_labels[i]], axis=0)

        cum_test_x_chunks.append(split.test_features[i])
        cum_test_y_chunks.append(split.test_labels[i])
        x_test = np.concatenate(cum_test_x_chunks, axis=0)
        y_test = np.concatenate(cum_test_y_chunks, axis=0)

        t0 = time.time()
        acc, _ = train_head(
            x_train=x_train,
            y_train=y_train,
            x_test=x_test,
            y_test=y_test,
            num_classes=hi,
            seed=seed,
            num_epochs=num_epochs,
            batch_size=batch_size,
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            device=device,
        )
        dt = time.time() - t0

        ir = IncrementResult(
            increment=i,
            classes_seen=hi,
            train_n=int(len(y_train)),
            test_n=int(len(y_test)),
            accuracy=float(acc),
            train_time_s=float(dt),
        )
        result.increments.append(ir)
        if log:
            print(
                f"  inc {i:02d} classes={hi:3d} train_n={ir.train_n:6d} test_n={ir.test_n:6d} "
                f"acc={ir.accuracy:.4f} t={ir.train_time_s:.1f}s"
            )

    return result
