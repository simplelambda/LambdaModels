"""Ordinal and one-hot categorical encoders with explicit unknown-category policies."""

from __future__ import annotations

from typing import Any

from lambdamodels.core.errors import MissingDependencyError
from lambdamodels.preprocessing.scalers import _SklearnTransformerAdapter


def _require_sklearn_prep(feature: str) -> Any:
    try:
        import sklearn.preprocessing as skp

        return skp
    except ImportError as exc:
        raise MissingDependencyError("scikit-learn", "classical", feature=feature) from exc


class OrdinalEncoder(_SklearnTransformerAdapter):
    """Ordinal encoder with explicit unknown and missing value handling."""

    _component_id = "preprocessing.ordinal_encoder"

    def __init__(
        self,
        *,
        handle_unknown: str = "use_encoded_value",
        unknown_value: int | float = -1,
        encoded_missing_value: int | float = -2,
    ) -> None:
        skp = _require_sklearn_prep("OrdinalEncoder")
        params: dict[str, Any] = {
            "handle_unknown": handle_unknown,
            "encoded_missing_value": encoded_missing_value,
        }
        if handle_unknown == "use_encoded_value":
            params["unknown_value"] = unknown_value
        super().__init__(skp.OrdinalEncoder(**params), params)


class OneHotEncoder(_SklearnTransformerAdapter):
    """One-hot categorical encoder returning dense float arrays by default."""

    _component_id = "preprocessing.one_hot_encoder"

    def __init__(
        self,
        *,
        handle_unknown: str = "ignore",
        sparse_output: bool = False,
        drop: str | None = None,
    ) -> None:
        skp = _require_sklearn_prep("OneHotEncoder")
        params = {
            "handle_unknown": handle_unknown,
            "sparse_output": sparse_output,
            "drop": drop,
        }
        super().__init__(skp.OneHotEncoder(**params), params)
