"""Tests for CPU NumPy/SciPy pairwise distances and reusable masking/geometric transforms."""

from __future__ import annotations

import numpy as np
import pytest

from lambdamodels.distances.numpy_distances import (
    pairwise_distance_blocks_np,
    pairwise_distances_np,
)
from lambdamodels.transforms import (
    BlockMask,
    ComposeTransforms,
    CoordinateNoise,
    EdgeMask,
    FeatureMask,
    NodeMask,
    RandomApply,
    RandomChoice,
    RandomElementMask,
    RandomRotation3D,
    RandomTranslation,
)


@pytest.mark.parametrize(
    "metric",
    ["euclidean", "squared_euclidean", "manhattan", "chebyshev", "minkowski", "cosine"],
)
def test_cpu_pairwise_distances_and_blockwise_equivalence(metric: str) -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(15, 4))
    Y = rng.normal(size=(10, 4))

    full_self = pairwise_distances_np(X, metric=metric, p=3.0)
    assert full_self.shape == (15, 15)
    assert np.allclose(full_self, full_self.T, atol=1e-10)
    assert np.allclose(np.diag(full_self), 0.0, atol=1e-10)

    full_rect = pairwise_distances_np(X, Y, metric=metric, p=3.0)
    reconstructed = np.empty_like(full_rect)
    for r_sl, c_sl, block in pairwise_distance_blocks_np(X, Y, metric=metric, p=3.0, block_size=4):
        reconstructed[r_sl, c_sl] = block
    assert np.allclose(reconstructed, full_rect, atol=1e-10)


def test_masking_and_geometric_transforms_reproducibility_numpy() -> None:
    x = np.ones((6, 8), dtype=np.float64)
    # Two instances with the same seed produce identical sequences; repeated calls produce distinct masks
    t1 = RandomElementMask(p=0.5, seed=7)
    t2 = RandomElementMask(p=0.5, seed=7)
    m1a, mask1a = t1(x)
    m1b, mask1b = t1(x)
    m2a, mask2a = t2(x)
    m2b, mask2b = t2(x)
    assert np.array_equal(m1a, m2a) and np.array_equal(mask1a, mask2a)
    assert np.array_equal(m1b, m2b) and np.array_equal(mask1b, mask2b)
    assert not np.array_equal(mask1a, mask1b)

    # Stateless per-call seed override always matches
    _, ms1 = t1(x, seed=99)
    _, ms2 = t1(x, seed=99)
    assert np.array_equal(ms1, ms2)

    fm, fmask = FeatureMask(p=0.5, seed=3)(x)
    assert fm.shape == x.shape and fmask.shape == (8,)

    bm, bmask = BlockMask(block_size=2, axis=1, seed=1)(x)
    assert bm.shape == x.shape and int(bmask[0].sum()) == 2

    nm, nmask = NodeMask(p=0.5, seed=2)(x)
    assert nm.shape == x.shape and nmask.shape == (6,)

    edges = np.array([[0, 1, 2, 3, 4], [1, 2, 3, 4, 0]])
    kept, dropped = EdgeMask(p=0.4, seed=5)(edges)
    assert kept.shape[0] == 2 and kept.shape[1] + int(dropped.sum()) == 5

    coords = np.random.default_rng(0).normal(size=(10, 3))
    rot = RandomRotation3D(seed=11)(coords)
    # SO(3) rotation preserves pairwise distances!
    assert np.allclose(pairwise_distances_np(coords), pairwise_distances_np(rot), atol=1e-10)

    pipe = ComposeTransforms([RandomRotation3D(seed=1), RandomTranslation(scale=0.5, seed=2), CoordinateNoise(std=0.01, seed=3)])
    res = pipe(coords)
    assert res.data.shape == coords.shape and len(res.provenance) == 3
    assert RandomApply(CoordinateNoise(std=0.1, seed=0), p=1.0, seed=0)(coords).shape == coords.shape
    assert RandomChoice([RandomTranslation(1.0, seed=0), CoordinateNoise(0.1, seed=0)], seed=0)(coords).shape == coords.shape


def test_transforms_preserve_torch_device_and_dtype() -> None:
    torch = pytest.importorskip("torch")
    coords = torch.randn(8, 3, dtype=torch.float64)
    rot = RandomRotation3D(seed=0)(coords)
    assert rot.dtype == torch.float64 and rot.device == coords.device
    masked, mask = RandomElementMask(p=0.3, seed=0)(coords)
    assert masked.dtype == torch.float64 and mask.dtype == torch.bool
