"""Optional adapters for XGBoost, LightGBM, and CatBoost estimators."""

from __future__ import annotations

import copy
from typing import Any

from lambdamodels.core.errors import ContractError
from lambdamodels.models.classical.base import ClassicalEstimator


class XGBoostEstimator(ClassicalEstimator):
    """Optional XGBoost estimator adapter (requires ``lambdamodels[boosting]``)."""

    ALGORITHMS = {
        "xgboost_classifier": ("xgboost", "XGBClassifier", True, True, True),
        "xgboost_regressor": ("xgboost", "XGBRegressor", True, False, True),
    }
    BACKEND_NAME = "xgboost"
    PACKAGE_NAME = "xgboost"
    INSTALL_EXTRA = "boosting"


class LightGBMEstimator(ClassicalEstimator):
    """Optional LightGBM estimator adapter (requires ``lambdamodels[boosting]``)."""

    ALGORITHMS = {
        "lightgbm_classifier": ("lightgbm", "LGBMClassifier", True, True, True),
        "lightgbm_regressor": ("lightgbm", "LGBMRegressor", True, False, True),
    }
    BACKEND_NAME = "lightgbm"
    PACKAGE_NAME = "lightgbm"
    INSTALL_EXTRA = "boosting"


class CatBoostEstimator(ClassicalEstimator):
    """Optional CatBoost estimator adapter (requires ``lambdamodels[boosting]``)."""

    ALGORITHMS = {
        "catboost_classifier": ("catboost", "CatBoostClassifier", True, True, True),
        "catboost_regressor": ("catboost", "CatBoostRegressor", True, False, True),
    }
    BACKEND_NAME = "catboost"
    PACKAGE_NAME = "catboost"
    INSTALL_EXTRA = "boosting"

    def _build_backend_kwargs(self) -> dict[str, Any]:
        params = copy.deepcopy(dict(self.parameters or {}))
        if "random_seed" in params or "thread_count" in params:
            raise ContractError(
                "RESOURCE_OVERRIDE",
                "Use explicit seed/threads instead of random_seed/thread_count overrides.",
            )
        params["random_seed"] = self.seed
        params["thread_count"] = self.threads
        params.setdefault("verbose", False)
        return params


def build_xgboost_classifier(
    *, parameters: dict[str, Any] | None = None, seed: int = 0, threads: int = 1, **kw: Any
) -> XGBoostEstimator:
    return XGBoostEstimator(
        "xgboost_classifier", {**(parameters or {}), **kw}, seed=seed, threads=threads
    )


def build_xgboost_regressor(
    *, parameters: dict[str, Any] | None = None, seed: int = 0, threads: int = 1, **kw: Any
) -> XGBoostEstimator:
    return XGBoostEstimator(
        "xgboost_regressor", {**(parameters or {}), **kw}, seed=seed, threads=threads
    )


def build_lightgbm_classifier(
    *, parameters: dict[str, Any] | None = None, seed: int = 0, threads: int = 1, **kw: Any
) -> LightGBMEstimator:
    return LightGBMEstimator(
        "lightgbm_classifier", {**(parameters or {}), **kw}, seed=seed, threads=threads
    )


def build_lightgbm_regressor(
    *, parameters: dict[str, Any] | None = None, seed: int = 0, threads: int = 1, **kw: Any
) -> LightGBMEstimator:
    return LightGBMEstimator(
        "lightgbm_regressor", {**(parameters or {}), **kw}, seed=seed, threads=threads
    )


def build_catboost_classifier(
    *, parameters: dict[str, Any] | None = None, seed: int = 0, threads: int = 1, **kw: Any
) -> CatBoostEstimator:
    return CatBoostEstimator(
        "catboost_classifier", {**(parameters or {}), **kw}, seed=seed, threads=threads
    )


def build_catboost_regressor(
    *, parameters: dict[str, Any] | None = None, seed: int = 0, threads: int = 1, **kw: Any
) -> CatBoostEstimator:
    return CatBoostEstimator(
        "catboost_regressor", {**(parameters or {}), **kw}, seed=seed, threads=threads
    )
