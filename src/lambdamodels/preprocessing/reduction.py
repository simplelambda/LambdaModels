"""Dimensionality reduction transformers."""

from __future__ import annotations

from typing import Any

from lambdamodels.core.errors import MissingDependencyError
from lambdamodels.preprocessing.scalers import _SklearnTransformerAdapter


class PCATransformer(_SklearnTransformerAdapter):
    """Principal Component Analysis backed by ``sklearn.decomposition.PCA``."""

    _component_id = "preprocessing.pca"

    def __init__(
        self,
        *,
        n_components: int | float | None = None,
        whiten: bool = False,
        random_state: int | None = 0,
    ) -> None:
        try:
            import sklearn.decomposition as skd
        except ImportError as exc:
            raise MissingDependencyError(
                "scikit-learn", "classical", feature="PCATransformer"
            ) from exc
        params = {"n_components": n_components, "whiten": whiten, "random_state": random_state}
        super().__init__(skd.PCA(**params), params)

    @property
    def explained_variance_ratio_(self) -> Any:
        return self._backend.explained_variance_ratio_
