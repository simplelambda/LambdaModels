"""Individually implemented strategies; existing imports stay valid."""

from typing import TYPE_CHECKING

from lambdamodels.core.lazy import LazyExports

if TYPE_CHECKING:
    from .Agglomerative import Agglomerative
    from .DBSCAN import DBSCAN
    from .HDBSCAN import HDBSCAN
    from .KMeans import KMeans
    from .KMedoids import KMedoids
    from .MiniBatchKMeans import MiniBatchKMeans
LazyExports.install(
    __name__,
    {
        name: (f"lambdamodels.clustering.algorithms.{name}", name)
        for name in ("Agglomerative", "DBSCAN", "HDBSCAN", "KMeans", "KMedoids", "MiniBatchKMeans")
    },
)
__all__ = ["Agglomerative", "DBSCAN", "HDBSCAN", "KMeans", "KMedoids", "MiniBatchKMeans"]
