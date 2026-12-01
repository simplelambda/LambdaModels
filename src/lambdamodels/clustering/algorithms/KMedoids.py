"""K-Medoids (PAM Build + Swap) clustering supporting vector and precomputed dissimilarities."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..backend import clustering_array, diagnostics
from ..base import ArrayInput, ClusterCapabilities, Clusterer, ClusteringResult

if TYPE_CHECKING:
    from lambdamodels.distances import Distance


class KMedoids(Clusterer):
    """Exact PAM-style K-Medoids clustering for vector features or precomputed dissimilarities.

    Unlike K-Means, K-Medoids selects actual data points (medoids) as cluster
    representatives and therefore operates directly on arbitrary precomputed
    dissimilarity matrices such as Fused Gromov-Wasserstein (FGW) distance
    matrices. Runs without PyTorch or scikit-learn.
    """

    capabilities = ClusterCapabilities(
        native_metrics=frozenset(
            {"euclidean", "squared_euclidean", "manhattan", "chebyshev", "cosine"}
        ),
        supports_precomputed=True,
        supports_centers=True,
        supports_prediction=False,
        supports_noise=False,
        supports_probabilities=False,
    )

    def __init__(
        self,
        n_clusters: int = 8,
        *,
        distance: str | Distance = "euclidean",
        max_iter: int = 100,
        seed: int = 0,
        max_pairwise_bytes: int | None = 256 * 1024**2,
    ) -> None:
        if isinstance(n_clusters, bool) or not isinstance(n_clusters, int) or n_clusters < 1:
            raise ValueError("n_clusters must be a positive integer.")
        if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter < 1:
            raise ValueError("max_iter must be a positive integer.")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("seed must be a non-negative integer.")
        self.n_clusters = n_clusters
        self.distance = distance
        self.max_iter = max_iter
        self.seed = seed
        self.max_pairwise_bytes = max_pairwise_bytes

    def cluster(self, features: ArrayInput) -> ClusteringResult:
        """Partition samples into ``n_clusters`` medoid-centered clusters."""
        from lambdamodels.distances.numpy_distances import pairwise_distances_np

        array = clustering_array(features, self.distance, self.max_pairwise_bytes)
        n = array.shape[0]
        if self.n_clusters > n:
            raise ValueError(f"n_clusters ({self.n_clusters}) cannot exceed sample count ({n}).")

        if self.distance == "precomputed":
            dist_matrix = np.asarray(array, dtype=np.float64)
            metric_name = "precomputed"
        elif isinstance(self.distance, str):
            metric_name = self.distance.strip().lower().replace(" ", "_")
            dist_matrix = pairwise_distances_np(array, metric=metric_name)
        else:
            from ..backend import pairwise

            dist_matrix = pairwise(self.distance, array, max_pairwise_bytes=self.max_pairwise_bytes)
            metric_name = "precomputed"

        # Deterministic PAM BUILD initialization
        rng = np.random.default_rng(self.seed)
        first = int(np.argmin(dist_matrix.sum(axis=1)))
        medoids = [first]
        min_dists = dist_matrix[:, first].copy()
        for _ in range(1, self.n_clusters):
            # Choose point maximizing total distance reduction (greedy BUILD)
            gains = np.maximum(min_dists[:, None] - dist_matrix, 0.0).sum(axis=0)
            gains[medoids] = -1.0
            best = int(np.argmax(gains))
            if gains[best] <= 0.0:
                remaining = [i for i in range(n) if i not in medoids]
                best = int(rng.choice(remaining))
            medoids.append(best)
            min_dists = np.minimum(min_dists, dist_matrix[:, best])

        medoid_arr = np.asarray(medoids, dtype=np.int64)
        # PAM SWAP refinement
        iterations = 0
        for it in range(self.max_iter):
            iterations = it + 1
            assign_dists = dist_matrix[:, medoid_arr]
            labels = np.argmin(assign_dists, axis=1)
            current_cost = float(assign_dists[np.arange(n), labels].sum())
            improved = False
            for k in range(self.n_clusters):
                members = np.flatnonzero(labels == k)
                if len(members) == 0:
                    continue
                sub = dist_matrix[np.ix_(members, members)]
                best_member = int(members[int(np.argmin(sub.sum(axis=1)))])
                if best_member != medoid_arr[k]:
                    candidate = medoid_arr.copy()
                    candidate[k] = best_member
                    cand_cost = float(dist_matrix[:, candidate].min(axis=1).sum())
                    if cand_cost + 1e-12 < current_cost:
                        medoid_arr = candidate
                        current_cost = cand_cost
                        improved = True
            if not improved:
                break

        final_dists = dist_matrix[:, medoid_arr]
        labels = np.argmin(final_dists, axis=1).astype(np.int64)
        total_cost = float(final_dists[np.arange(n), labels].sum())
        centers = None if metric_name == "precomputed" else array[medoid_arr].copy()

        return ClusteringResult.from_labels(
            labels,
            centers=centers,
            inertia=total_cost,
            diagnostics={
                **diagnostics(
                    "KMedoids",
                    metric_name,
                    {"n_clusters": self.n_clusters, "max_iter": self.max_iter, "seed": self.seed},
                ),
                "backend": "numpy",
                "medoid_indices": [int(i) for i in medoid_arr],
                "total_dissimilarity": total_cost,
                "iterations": iterations,
            },
        )
