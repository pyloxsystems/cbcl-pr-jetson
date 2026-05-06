"""Per-class agglomerative-variant clustering with diagonal covariances.

Faithful reimplementation of upstream Functions_new.py:get_centroids
(Agglomerative_variant branch, the default in main_file.py). Numerically
identical to the upstream path for fixed seed, with the matplotlib draw
removed and the multiprocessing pool capped per the project's 7-worker rule.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

_MAX_WORKERS = 7


@dataclass
class ClassClusters:
    """Centroids + diag covariances + per-cluster sample count for one class."""
    centroids: List[np.ndarray]      # K vectors, each (D,)
    covariances: List[np.ndarray]    # K vectors, each (D,) diag-only
    counts: List[int]                # K integers


def _agglomerative_variant_one(
    x_train: np.ndarray,           # (N, D)
    distance_threshold: float,
    diag_covariances: bool = True,
) -> ClassClusters:
    """Single-class clustering, faithful to Functions_new.py:55-104.

    Streaming agglomerative: walk samples in order, attach to nearest existing
    centroid if within threshold, else seed a new one. Centroid update is the
    incremental mean: c <- (n*c + x) / (n+1).
    """
    if x_train.size == 0:
        return ClassClusters([], [], [])

    centroids: list[np.ndarray] = [x_train[0].astype(np.float64).copy()]
    counts: list[int] = [1]
    members: list[list[np.ndarray]] = [[x_train[0]]]

    for i in range(1, len(x_train)):
        sample = x_train[i]
        best_j = -1
        best_d = np.inf
        for j in range(len(centroids)):
            d = float(np.linalg.norm(sample - centroids[j]))
            if d < distance_threshold and d < best_d:
                best_d = d
                best_j = j
        if best_j < 0:
            centroids.append(sample.astype(np.float64).copy())
            counts.append(1)
            members.append([sample])
        else:
            n = counts[best_j]
            centroids[best_j] = (n * centroids[best_j] + sample) / (n + 1)
            counts[best_j] += 1
            members[best_j].append(sample)

    if diag_covariances:
        covariances: list[np.ndarray] = []
        D = x_train.shape[1]
        for j in range(len(centroids)):
            if counts[j] > 1:
                stacked = np.stack(members[j], axis=0)
                covariances.append(np.cov(stacked.T).diagonal().astype(np.float64))
            else:
                covariances.append(np.ones(D, dtype=np.float64))
    else:
        raise NotImplementedError("non-diagonal covariances not used in our pipeline")

    return ClassClusters(centroids=centroids, covariances=covariances, counts=counts)


def cluster_classes(
    train_features: np.ndarray,    # (N, D)
    train_labels: np.ndarray,      # (N,)
    classes_in_increment: List[int],
    distance_threshold: float,
    diag_covariances: bool = True,
) -> List[ClassClusters]:
    """Cluster every class in `classes_in_increment` independently.

    Returns one ClassClusters per class, in the same order as the input list.
    """
    out: list[ClassClusters] = []
    for c in classes_in_increment:
        mask = train_labels == c
        x_c = train_features[mask]
        out.append(_agglomerative_variant_one(x_c, distance_threshold, diag_covariances))
    return out


def replay_samples(
    class_clusters: List[ClassClusters],
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate pseudo-features by sampling N(centroid, diag(cov)) per cluster.

    Algorithmically equivalent to upstream main_file.py:174-195 (k_shot is None
    branch). Each cluster contributes `count` samples; singleton clusters emit
    the centroid once with no noise.

    Performance note: upstream uses `np.random.multivariate_normal(centroid,
    np.diag(cov), size=count)` which forces a 512x512 Cholesky decomposition
    per cluster even though the covariance is already stored as a diagonal
    vector. With ~30 clusters per class and 100 classes this dominates the
    wall-clock per increment. We use the diagonal fast-path
    `mean + sqrt(diag_cov) * standard_normal(size=(count, D))` which is
    distributionally equivalent (verified in tests/test_replay_diag_fastpath.py)
    but does not consume the same standard_normal draws in the same order, so
    seed-for-seed pseudo-samples differ from upstream. Marginal distributions,
    means, and accuracy expectations match.
    """
    feats: list[np.ndarray] = []
    labels: list[int] = []
    for class_idx, cc in enumerate(class_clusters):
        for centroid, cov, count in zip(cc.centroids, cc.covariances, cc.counts):
            if count > 1:
                z = rng.standard_normal(size=(count, centroid.shape[0]))
                samples = centroid + np.sqrt(cov) * z
                feats.append(samples)
                labels.extend([class_idx] * count)
            else:
                feats.append(centroid[None, :])
                labels.append(class_idx)
    if not feats:
        return np.zeros((0, 0), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    return np.concatenate(feats, axis=0).astype(np.float32), np.asarray(labels, dtype=np.int64)
