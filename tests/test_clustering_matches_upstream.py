"""Numerical-equivalence test: src/clustering.py vs upstream/Functions_new.py.

The upstream Agglomerative_variant clustering is the algorithm we depend on
for the FP32 baseline. If our reimplementation diverges, every downstream
accuracy number is meaningless. This test pins them to identical centroids,
covariances, and counts on a synthetic input.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "upstream"))

from src.clustering import _agglomerative_variant_one
from Functions_new import get_centroids as upstream_get_centroids


def _make_synthetic(seed: int, n: int = 80, d: int = 64) -> np.ndarray:
    """Three Gaussian blobs, 64-d, separated enough to cluster cleanly."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 5.0, size=(3, d))
    labels = rng.integers(0, 3, size=n)
    samples = centers[labels] + rng.normal(0, 0.3, size=(n, d))
    return samples.astype(np.float32)


@pytest.mark.parametrize("seed", [0, 1, 42, 1337])
@pytest.mark.parametrize("d_best", [3.0, 5.0, 8.0])
def test_centroids_match(seed: int, d_best: float):
    x = _make_synthetic(seed)

    upstream_pack = [x, d_best, "Agglomerative_variant", True, True]
    up_centroids, up_covariances, up_counts = upstream_get_centroids(upstream_pack)

    ours = _agglomerative_variant_one(x, d_best, diag_covariances=True)

    assert len(ours.centroids) == len(up_centroids), (
        f"cluster count differs: ours={len(ours.centroids)} upstream={len(up_centroids)}"
    )
    assert ours.counts == list(up_counts), (
        f"counts differ: ours={ours.counts} upstream={list(up_counts)}"
    )

    for j in range(len(up_centroids)):
        np.testing.assert_allclose(
            np.asarray(ours.centroids[j]),
            np.asarray(up_centroids[j]),
            rtol=1e-5, atol=1e-6,
            err_msg=f"centroid {j} mismatch",
        )
        np.testing.assert_allclose(
            np.asarray(ours.covariances[j]),
            np.asarray(up_covariances[j]),
            rtol=1e-5, atol=1e-6,
            err_msg=f"covariance {j} mismatch",
        )


def test_empty_input():
    """Upstream returns [] for empty input; ours must too."""
    x = np.zeros((0, 32), dtype=np.float32)
    ours = _agglomerative_variant_one(x, 5.0, diag_covariances=True)
    assert ours.centroids == []
    assert ours.counts == []
