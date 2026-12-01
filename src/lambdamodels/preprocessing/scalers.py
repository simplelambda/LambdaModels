"""Train-scoped and native scikit-learn feature scalers."""

from __future__ import annotations

import copy
from collections.abc import Sequence
from typing import Any

import numpy as np

from lambdamodels.core.errors import ContractError, MissingDependencyError


def _require_sklearn(feature: str) -> Any:
    try:
        import sklearn.preprocessing as skp

        return skp
    except ImportError as exc:
        raise MissingDependencyError("scikit-learn", "classical", feature=feature) from exc


class TrainStandardizer:
    """Explicit train/fold-scoped standardizer with portable JSON state.

    Enforces that ``fit`` receives only rows labeled ``"train"`` with unique IDs
    and finite values, and refuses to silently refit or transform across mismatched
    folds.
    """

    def __init__(self) -> None:
        self._state: dict[str, Any] | None = None

    @property
    def is_fitted(self) -> bool:
        return self._state is not None

    def fit(
        self,
        values: Any,
        *,
        ids: Sequence[str],
        splits: Sequence[str],
        fold: str = "default",
    ) -> TrainStandardizer:
        if self._state is not None:
            raise ContractError(
                "STATE_ALREADY_FITTED", "Create independent state for another fold/trial."
            )
        data = np.asarray(values, dtype=np.float64)
        if (
            data.ndim != 2
            or len(ids) != len(data)
            or len(splits) != len(data)
            or not len(data)
            or set(splits) != {"train"}
        ):
            raise ContractError(
                "SPLIT_LEAKAGE", "Fit requires matching identified train-only rows."
            )
        if len(set(ids)) != len(ids) or not np.isfinite(data).all():
            raise ContractError("INVALID_DATA", "Training ids must be unique and data finite.")
        scale = data.std(axis=0)
        self._state = {
            "state_version": "train-standardizer-v1",
            "fold": fold,
            "train_ids": list(ids),
            "mean": data.mean(axis=0).tolist(),
            "scale": np.where(scale > 0, scale, 1.0).tolist(),
        }
        return self

    def transform(self, values: Any, *, fold: str = "default") -> np.ndarray:
        if self._state is None or fold != self._state["fold"]:
            raise ContractError(
                "FOLD_STATE_MISMATCH", "Fit/restore matching training-fold state first."
            )
        data = np.asarray(values, dtype=np.float64)
        if data.ndim != 2 or data.shape[1] != len(self._state["mean"]):
            raise ContractError("SHAPE_MISMATCH", "Standardizer width differs from training.")
        return (data - self._state["mean"]) / self._state["scale"]

    def inverse_transform(self, values: Any, *, fold: str = "default") -> np.ndarray:
        if self._state is None or fold != self._state["fold"]:
            raise ContractError(
                "FOLD_STATE_MISMATCH", "Fit/restore matching training-fold state first."
            )
        data = np.asarray(values, dtype=np.float64)
        if data.ndim != 2 or data.shape[1] != len(self._state["mean"]):
            raise ContractError("SHAPE_MISMATCH", "Standardizer width differs from training.")
        return data * self._state["scale"] + self._state["mean"]

    def state_dict(self) -> dict[str, Any]:
        if self._state is None:
            raise ContractError("UNFITTED_STATE", "No fitted state.")
        return copy.deepcopy(self._state)

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> TrainStandardizer:
        """Restore portable fold-specific state, never refit on validation data."""
        if (
            set(state) != {"state_version", "fold", "train_ids", "mean", "scale"}
            or state["state_version"] != "train-standardizer-v1"
        ):
            raise ContractError("CONTRACT_VERSION", "Unsupported standardizer state.")
        mean, scale = np.asarray(state["mean"]), np.asarray(state["scale"])
        if (
            mean.ndim != 1
            or not len(mean)
            or scale.shape != mean.shape
            or not np.isfinite(mean).all()
            or not np.isfinite(scale).all()
            or np.any(scale <= 0)
        ):
            raise ContractError("INVALID_STATE", "Invalid standardizer statistics.")
        if not state["train_ids"] or len(set(state["train_ids"])) != len(state["train_ids"]):
            raise ContractError("INVALID_STATE", "Training ids must be explicit and unique.")
        result = cls()
        result._state = copy.deepcopy(state)
        return result

    def get_config(self) -> dict[str, Any]:
        return {"type": "preprocessing.train_standardizer"}


class _SklearnTransformerAdapter:
    """Thin adapter around mature scikit-learn transformers preserving fit/transform separation."""

    _component_id: str = ""

    def __init__(self, backend_estimator: Any, params: dict[str, Any]) -> None:
        self._backend = backend_estimator
        self._params = copy.deepcopy(params)
        self._fitted = False

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    @property
    def backend(self) -> Any:
        return self._backend

    def fit(self, X: Any, y: Any = None) -> Any:
        self._backend.fit(X, y)
        self._fitted = True
        return self

    def transform(self, X: Any) -> Any:
        if not self._fitted:
            raise ContractError("UNFITTED_STATE", f"{type(self).__name__} must be fitted first.")
        return self._backend.transform(X)

    def fit_transform(self, X: Any, y: Any = None) -> Any:
        self.fit(X, y)
        return self.transform(X)

    def inverse_transform(self, X: Any) -> Any:
        if not self._fitted:
            raise ContractError("UNFITTED_STATE", f"{type(self).__name__} must be fitted first.")
        if not hasattr(self._backend, "inverse_transform"):
            raise ContractError(
                "UNSUPPORTED_CAPABILITY",
                f"{type(self).__name__} does not support inverse_transform.",
            )
        return self._backend.inverse_transform(X)

    def __sklearn_is_fitted__(self) -> bool:
        return self._fitted

    def __sklearn_tags__(self) -> Any:
        from sklearn.utils._tags import Tags, TargetTags

        return Tags(estimator_type=None, target_tags=TargetTags(required=False))

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        del deep
        return copy.deepcopy(self._params)

    def set_params(self, **params: Any) -> Any:
        self._backend.set_params(**params)
        self._params.update(params)
        for k, v in params.items():
            if hasattr(self, k):
                setattr(self, k, v)
        self._fitted = False
        return self

    def get_config(self) -> dict[str, Any]:
        return {"type": self._component_id, **copy.deepcopy(self._params)}


class StandardScaler(_SklearnTransformerAdapter):
    """Zero-mean unit-variance feature scaler backed by ``sklearn.preprocessing.StandardScaler``."""

    _component_id = "preprocessing.standard_scaler"

    def __init__(self, *, with_mean: bool = True, with_std: bool = True) -> None:
        skp = _require_sklearn("StandardScaler")
        params = {"with_mean": with_mean, "with_std": with_std}
        super().__init__(skp.StandardScaler(**params), params)


class MinMaxScaler(_SklearnTransformerAdapter):
    """Min-max feature scaler backed by ``sklearn.preprocessing.MinMaxScaler``."""

    _component_id = "preprocessing.minmax_scaler"

    def __init__(
        self,
        *,
        feature_range: tuple[float, float] = (0.0, 1.0),
        clip: bool = False,
    ) -> None:
        skp = _require_sklearn("MinMaxScaler")
        params = {"feature_range": tuple(feature_range), "clip": clip}
        super().__init__(skp.MinMaxScaler(**params), params)


class RobustScaler(_SklearnTransformerAdapter):
    """Median/IQR robust scaler backed by ``sklearn.preprocessing.RobustScaler``."""

    _component_id = "preprocessing.robust_scaler"

    def __init__(
        self,
        *,
        with_centering: bool = True,
        with_scaling: bool = True,
        quantile_range: tuple[float, float] = (25.0, 75.0),
    ) -> None:
        skp = _require_sklearn("RobustScaler")
        params = {
            "with_centering": with_centering,
            "with_scaling": with_scaling,
            "quantile_range": tuple(quantile_range),
        }
        super().__init__(skp.RobustScaler(**params), params)
