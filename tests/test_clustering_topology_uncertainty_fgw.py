"""Tests for clustering, topology, uncertainty/calibration, and optimal transport (FGW)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from lambdamodels.clustering import (
    DBSCAN,
    HDBSCAN,
    Agglomerative,
    KMeans,
    MiniBatchKMeans,
    silhouette_score,
    stability,
)
from lambdamodels.optimal_transport import (
    FGWMatrixBuilder,
    FusedGromovWassersteinDistance,
    InMemoryBlockStore,
    StructuredMeasure,
)
from lambdamodels.topology import (
    MergeTree,
    StableRegionSelector,
    SuperlevelMergeTree,
    weighted_iou,
)
from lambdamodels.uncertainty import (
    EmpiricalNullCalibrator,
    bootstrap_quantile,
    bootstrap_statistic,
)


def test_clustering_algorithms_precomputed_and_diagnostics() -> None:
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0.0, 0.2, (15, 3)), rng.normal(4.0, 0.2, (15, 3))])

    km = KMeans(n_clusters=2, seed=0)
    res = km.cluster(X)
    assert res.n_clusters == 2 and len(res.labels) == 30
    assert silhouette_score(X, res.labels) > 0.7

    mb = MiniBatchKMeans(n_clusters=2, seed=0).cluster(X)
    assert mb.n_clusters == 2

    agg = Agglomerative(n_clusters=2, linkage="ward").cluster(X)
    assert agg.n_clusters == 2
    with pytest.raises(ValueError):
        Agglomerative(n_clusters=2, linkage="ward", distance="manhattan").cluster(X)

    # Precomputed dissimilarity matrix
    dists = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=-1)
    db = DBSCAN(eps=1.0, min_samples=3, distance="precomputed").cluster(dists)
    assert db.n_clusters == 2
    hdb = HDBSCAN(min_cluster_size=5, distance="precomputed").cluster(dists)
    assert hdb.n_clusters >= 1

    stab = stability(X, [KMeans(n_clusters=2, seed=0), KMeans(n_clusters=2, seed=1), KMeans(n_clusters=2, seed=2)])
    assert stab.median > 0.9


def test_topology_merge_tree_and_stable_regions(tmp_path: Path) -> None:
    values = np.array([1.0, 3.0, 2.0, 4.0, 0.5])
    edges = np.array([[0, 1], [1, 2], [2, 3], [3, 4]])
    tree = SuperlevelMergeTree().fit(values, edges)
    sel = StableRegionSelector().select(tree)
    assert len(sel.regions) >= 1
    assert weighted_iou(sel.regions[0].membership, sel.regions[0].membership) == 1.0

    # Portable JSON round-trip & backward compatibility with lambdaforge schema tag
    path = tmp_path / "tree.json"
    tree.save(path)
    loaded = MergeTree.load(path)
    assert np.allclose(loaded.values, tree.values)

    legacy = tree.to_dict()
    legacy["schema"] = "lambdaforge-superlevel-merge-tree:1"
    loaded_legacy = MergeTree.from_dict(legacy)
    assert np.allclose(loaded_legacy.values, tree.values)


def test_uncertainty_calibration_and_bootstrap() -> None:
    cal = EmpiricalNullCalibrator(tail="upper", alpha=0.2).fit(np.array([0.1, 0.2, 0.3, 0.4, 0.5]))
    res = cal.evaluate(0.6)
    assert np.isclose(res.p_value, 1.0 / 6.0)
    assert res.reject is True

    bs = bootstrap_statistic(np.array([1.0, 2.0, 3.0, 4.0, 5.0]), n_resamples=100, seed=0)
    assert bs.estimate == 3.0 and bs.interval[0] <= 3.0 <= bs.interval[1]
    bq = bootstrap_quantile(np.array([1.0, 2.0, 3.0, 4.0, 5.0]), 0.5, n_resamples=100, seed=0)
    assert bq.estimate == 3.0

    torch = pytest.importorskip("torch")
    from lambdamodels.uncertainty import ConformalPredictionInterval, TemperatureScaler

    logits = torch.randn(30, 3)
    targets = torch.randint(0, 3, (30,))
    scaler = TemperatureScaler().fit(logits, targets)
    assert scaler.temperature.item() > 0
    assert scaler(logits).shape == logits.shape

    preds = torch.randn(30, 2)
    y_true = preds + 0.1 * torch.randn(30, 2)
    cpi = ConformalPredictionInterval(miscoverage=0.1).fit(preds, y_true)
    bands = cpi(preds[:5])
    assert (bands["lower"] <= bands["prediction"]).all() and (bands["prediction"] <= bands["upper"]).all()


def test_fgw_structured_measure_and_bounded_memory_block_builder() -> None:
    m1 = StructuredMeasure.from_points(np.array([[0.0, 0.0], [1.0, 0.0]]), features=np.array([[1.0], [2.0]]))
    m2 = StructuredMeasure.from_points(np.array([[0.0, 0.0], [0.0, 2.0]]), features=np.array([[1.0], [3.0]]))
    dist = FusedGromovWassersteinDistance(alpha=0.5)

    # Bounded-memory guard works even without POT installed
    tiny_builder = FGWMatrixBuilder(dist, block_size=1, max_memory_bytes=16)
    with pytest.raises(MemoryError):
        list(tiny_builder.blocks([m1, m2], symmetric=True))

    # Neutral BlockStore protocol
    store = InMemoryBlockStore()
    try:
        import ot  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError, match="lambdamodels\\[optimal-transport\\]"):
            dist.solve(m1, m2)
    else:
        progress: list[tuple[int, int]] = []
        builder = FGWMatrixBuilder(dist, block_size=2)
        res1 = builder.build(
            [m1, m2],
            symmetric=True,
            block_store=store,
            progress_callback=lambda c, t: progress.append((c, t)),
        )
        assert res1.values.shape == (2, 2)
        assert len(store) > 0 and progress[-1][0] == progress[-1][1]
        res2 = builder.build([m1, m2], symmetric=True, block_store=store)
        assert np.allclose(res1.values, res2.values)
