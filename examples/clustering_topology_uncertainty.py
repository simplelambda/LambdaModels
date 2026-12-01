"""Example: Clustering, SuperlevelMergeTree topology, and EmpiricalNullCalibrator."""

from __future__ import annotations

import numpy as np

from lambdamodels.clustering import KMeans, silhouette_score
from lambdamodels.topology import StableRegionSelector, SuperlevelMergeTree
from lambdamodels.uncertainty import EmpiricalNullCalibrator, bootstrap_statistic


def main() -> None:
    rng = np.random.default_rng(42)
    X = np.vstack([rng.normal(0.0, 0.2, (20, 3)), rng.normal(3.5, 0.2, (20, 3))])
    res = KMeans(n_clusters=2, seed=0).cluster(X)
    print(f"KMeans clusters={res.n_clusters}, silhouette={silhouette_score(X, res.labels):.3f}")

    values = np.array([0.5, 2.0, 3.5, 1.5, 4.0, 1.0])
    edges = np.array([[0, 1], [1, 2], [2, 3], [3, 4], [4, 5]])
    tree = SuperlevelMergeTree().fit(values, edges)
    selection = StableRegionSelector().select(tree)
    print(
        f"SuperlevelMergeTree branches={len(tree.branches)}, stable_regions={len(selection.regions)}"
    )

    cal = EmpiricalNullCalibrator(tail="upper", alpha=0.1).fit(np.linspace(0.1, 1.0, 19))
    ev = cal.evaluate(1.2)
    bs = bootstrap_statistic(values, n_resamples=200, seed=0)
    print(f"Empirical null p={ev.p_value:.3f}, reject={ev.reject}; bootstrap CI={bs.interval}")


if __name__ == "__main__":
    main()
