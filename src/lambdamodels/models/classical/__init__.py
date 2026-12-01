"""Classical self-fitting machine learning estimators."""

from lambdamodels.models.classical.base import ClassicalEstimator
from lambdamodels.models.classical.boosting import (
    CatBoostEstimator,
    LightGBMEstimator,
    XGBoostEstimator,
)
from lambdamodels.models.classical.sklearn_estimators import SklearnEstimator

__all__ = [
    "CatBoostEstimator",
    "ClassicalEstimator",
    "LightGBMEstimator",
    "SklearnEstimator",
    "XGBoostEstimator",
]
