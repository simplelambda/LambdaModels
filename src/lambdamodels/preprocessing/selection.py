"""Feature selection transformers."""

from __future__ import annotations

from lambdamodels.core.errors import MissingDependencyError
from lambdamodels.preprocessing.scalers import _SklearnTransformerAdapter


class VarianceThresholdSelector(_SklearnTransformerAdapter):
    """Remove low-variance features via ``sklearn.feature_selection.VarianceThreshold``."""

    _component_id = "preprocessing.variance_threshold"

    def __init__(self, *, threshold: float = 0.0) -> None:
        try:
            import sklearn.feature_selection as skfs
        except ImportError as exc:
            raise MissingDependencyError(
                "scikit-learn", "classical", feature="VarianceThresholdSelector"
            ) from exc
        params = {"threshold": threshold}
        super().__init__(skfs.VarianceThreshold(**params), params)


class SelectKBestSelector(_SklearnTransformerAdapter):
    """Univariate supervised feature selection via ``sklearn.feature_selection.SelectKBest``."""

    _component_id = "preprocessing.select_k_best"

    def __init__(self, *, score_func: str = "f_classif", k: int | str = 10) -> None:
        try:
            import sklearn.feature_selection as skfs
        except ImportError as exc:
            raise MissingDependencyError(
                "scikit-learn", "classical", feature="SelectKBestSelector"
            ) from exc
        funcs = {
            "f_classif": skfs.f_classif,
            "f_regression": skfs.f_regression,
            "mutual_info_classif": skfs.mutual_info_classif,
            "mutual_info_regression": skfs.mutual_info_regression,
            "chi2": skfs.chi2,
        }
        if score_func not in funcs:
            raise ValueError(
                f"Unsupported score_func {score_func!r}; expected one of {sorted(funcs)}."
            )
        params = {"score_func": score_func, "k": k}
        super().__init__(skfs.SelectKBest(score_func=funcs[score_func], k=k), params)
