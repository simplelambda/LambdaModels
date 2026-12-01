"""Missing-value imputers backed by mature scikit-learn implementations."""

from __future__ import annotations

from typing import Any

from lambdamodels.core.errors import MissingDependencyError
from lambdamodels.preprocessing.scalers import _SklearnTransformerAdapter


def _require_impute(feature: str) -> Any:
    try:
        import sklearn.impute as ski

        return ski
    except ImportError as exc:
        raise MissingDependencyError("scikit-learn", "classical", feature=feature) from exc


class SimpleImputer(_SklearnTransformerAdapter):
    """Univariate missing-value imputation (mean, median, most_frequent, constant).

    Exposes ``keep_empty_features`` so callers explicitly control whether
    entirely missing columns are retained (filled with 0) or dropped.
    """

    _component_id = "preprocessing.simple_imputer"

    def __init__(
        self,
        *,
        strategy: str = "mean",
        fill_value: Any = None,
        add_indicator: bool = False,
        keep_empty_features: bool = False,
    ) -> None:
        if strategy not in {"mean", "median", "most_frequent", "constant"}:
            raise ValueError(
                "strategy must be one of 'mean', 'median', 'most_frequent', or 'constant'."
            )
        ski = _require_impute("SimpleImputer")
        self.strategy = strategy
        self.fill_value = fill_value
        self.add_indicator = add_indicator
        self.keep_empty_features = keep_empty_features
        params = {
            "strategy": strategy,
            "fill_value": fill_value,
            "add_indicator": add_indicator,
            "keep_empty_features": keep_empty_features,
        }
        super().__init__(ski.SimpleImputer(**params), params)


class KNNImputer(_SklearnTransformerAdapter):
    """k-Nearest Neighbors missing-value imputation."""

    _component_id = "preprocessing.knn_imputer"

    def __init__(
        self,
        *,
        n_neighbors: int = 5,
        weights: str = "uniform",
        add_indicator: bool = False,
        keep_empty_features: bool = False,
    ) -> None:
        ski = _require_impute("KNNImputer")
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.add_indicator = add_indicator
        self.keep_empty_features = keep_empty_features
        params = {
            "n_neighbors": n_neighbors,
            "weights": weights,
            "add_indicator": add_indicator,
            "keep_empty_features": keep_empty_features,
        }
        super().__init__(ski.KNNImputer(**params), params)


class IterativeImputer(_SklearnTransformerAdapter):
    """Multivariate chained-equation missing-value imputation."""

    _component_id = "preprocessing.iterative_imputer"

    def __init__(
        self,
        *,
        max_iter: int = 10,
        tol: float = 1e-3,
        initial_strategy: str = "mean",
        keep_empty_features: bool = False,
        random_state: int | None = 0,
    ) -> None:
        try:
            from sklearn.experimental import enable_iterative_imputer  # noqa: F401
            from sklearn.impute import IterativeImputer as _SkIterativeImputer
        except ImportError as exc:
            raise MissingDependencyError(
                "scikit-learn", "classical", feature="IterativeImputer"
            ) from exc
        self.max_iter = max_iter
        self.tol = tol
        self.initial_strategy = initial_strategy
        self.keep_empty_features = keep_empty_features
        self.random_state = random_state
        params = {
            "max_iter": max_iter,
            "tol": tol,
            "initial_strategy": initial_strategy,
            "keep_empty_features": keep_empty_features,
            "random_state": random_state,
        }
        super().__init__(_SkIterativeImputer(**params), params)
