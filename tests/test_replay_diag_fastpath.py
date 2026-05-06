"""Verify the diagonal fast-path is *distributionally* equivalent to
multivariate_normal.

NumPy's multivariate_normal does not draw the same standard_normal samples
in the same order as our manual `mean + sqrt(diag_cov) * standard_normal`,
so we cannot assert bit-equivalence. We instead assert the marginal
distribution matches (mean and std per dimension) within Monte Carlo error.
"""
from __future__ import annotations

import numpy as np


def _slow_path(rng_seed: int, mean: np.ndarray, diag_cov: np.ndarray, count: int) -> np.ndarray:
    rng = np.random.default_rng(rng_seed)
    return rng.multivariate_normal(mean, np.diag(diag_cov), size=count)


def _fast_path(rng_seed: int, mean: np.ndarray, diag_cov: np.ndarray, count: int) -> np.ndarray:
    rng = np.random.default_rng(rng_seed)
    z = rng.standard_normal(size=(count, mean.shape[0]))
    return mean + np.sqrt(diag_cov) * z


def test_fast_matches_slow_distribution():
    rng_init = np.random.default_rng(123)
    D = 64
    count = 50_000
    mean = rng_init.normal(size=D)
    diag_cov = np.abs(rng_init.normal(size=D)) + 0.1

    a = _slow_path(0, mean, diag_cov, count)
    b = _fast_path(0, mean, diag_cov, count)

    # Per-dimension means should match within 3 * Monte Carlo SE
    se = np.sqrt(diag_cov / count)
    np.testing.assert_allclose(a.mean(axis=0), b.mean(axis=0), atol=3 * se.max())
    np.testing.assert_allclose(a.mean(axis=0), mean, atol=3 * se.max())
    # Per-dimension std should match the target
    np.testing.assert_allclose(a.std(axis=0), b.std(axis=0), rtol=0.03)
    np.testing.assert_allclose(b.std(axis=0), np.sqrt(diag_cov), rtol=0.03)


def test_fast_path_shape():
    """Sanity: shape and dtype contract."""
    mean = np.zeros(8, dtype=np.float64)
    diag_cov = np.ones(8, dtype=np.float64)
    out = _fast_path(0, mean, diag_cov, 17)
    assert out.shape == (17, 8)
    assert out.dtype == np.float64
