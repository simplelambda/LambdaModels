"""Numerical feature transformations (log1p, power, quantile)."""

from __future__ import annotations

from typing import Any

import numpy as np

from lambdamodels.core.errors import MissingDependencyError
from lambdamodels.preprocessing.scalers import _SklearnTransformerAdapter


class Log1pTransformer:
    """Stateless ``log(1 + x)`` transformation with exact ``expm1`` inverse."""

    def __init__(self, *, validate_non_negative: bool = True) -> None:
        self.validate_non_negative = validate_non_negative

    def fit(self, X: Any, y: Any = None) -> Log1pTransformer:
        del y
        arr = np.asarray(X, dtype=np.float64)
        if self.validate_non_negative and np.any(arr < 0):
            raise ValueError("Log1pTransformer received negative values.")
        return self

    def transform(self, X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        if self.validate_non_negative and np.any(arr < 0):
            raise ValueError("Log1pTransformer received negative values.")
        return np.log1p(arr)

    def fit_transform(self, X: Any, y: Any = None) -> np.ndarray:
        return self.fit(X, y).transform(X)

    def inverse_transform(self, X: Any) -> np.ndarray:
        return np.expm1(np.asarray(X, dtype=np.float64))

    def get_config(self) -> dict[str, Any]:
        return {
            "type": "preprocessing.log1p",
            "validate_non_negative": self.validate_non_negative,
        }


class PowerTransformer(_SklearnTransformerAdapter):
    """Yeo-Johnson or Box-Cox power transformation."""

    _component_id = "preprocessing.power_transformer"

    def __init__(self, *, method: str = "yeo-johnson", standardize: bool = True) -> None:
        try:
            import sklearn.preprocessing as skp
        except ImportError as exc:
            raise MissingDependencyError(
                "scikit-learn", "classical", feature="PowerTransformer"
            ) from exc
        params = {"method": method, "standardize": standardize}
        super().__init__(skp.PowerTransformer(**params), params)


class QuantileTransformer(_SklearnTransformerAdapter):
    """Non-linear quantile transformation to uniform or normal distribution."""

    _component_id = "preprocessing.quantile_transformer"

    def __init__(
        self,
        *,
        n_quantiles: int = 1000,
        output_distribution: str = "uniform",
        random_state: int | None = 0,
    ) -> None:
        try:
            import sklearn.preprocessing as skp
        except ImportError as exc:
            raise MissingDependencyError(
                "scikit-learn", "classical", feature="QuantileTransformer"
            ) from exc
        params = {
            "n_quantiles": n_quantiles,
            "output_distribution": output_distribution,
            "random_state": random_state,
        }
        super().__init__(skp.QuantileTransformer(**params), params)
