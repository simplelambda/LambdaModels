"""Preprocessing, imputation, scaling, encoding, dimensionality reduction, and selection."""

from __future__ import annotations

from lambdamodels.core.lazy import LazyExports

LazyExports.install(
    __name__,
    {
        "CategoricalFeatureEncoder": (
            "lambdamodels.preprocessing.categorical",
            "CategoricalFeatureEncoder",
        ),
        "IterativeImputer": ("lambdamodels.preprocessing.imputers", "IterativeImputer"),
        "KNNImputer": ("lambdamodels.preprocessing.imputers", "KNNImputer"),
        "Log1pTransformer": ("lambdamodels.preprocessing.transforms", "Log1pTransformer"),
        "MinMaxScaler": ("lambdamodels.preprocessing.scalers", "MinMaxScaler"),
        "OneHotEncoder": ("lambdamodels.preprocessing.encoders", "OneHotEncoder"),
        "OrdinalEncoder": ("lambdamodels.preprocessing.encoders", "OrdinalEncoder"),
        "PCATransformer": ("lambdamodels.preprocessing.reduction", "PCATransformer"),
        "PowerTransformer": ("lambdamodels.preprocessing.transforms", "PowerTransformer"),
        "PreprocessingPipeline": ("lambdamodels.preprocessing.pipeline", "PreprocessingPipeline"),
        "QuantileTransformer": ("lambdamodels.preprocessing.transforms", "QuantileTransformer"),
        "RobustScaler": ("lambdamodels.preprocessing.scalers", "RobustScaler"),
        "SelectKBestSelector": ("lambdamodels.preprocessing.selection", "SelectKBestSelector"),
        "SimpleImputer": ("lambdamodels.preprocessing.imputers", "SimpleImputer"),
        "StandardScaler": ("lambdamodels.preprocessing.scalers", "StandardScaler"),
        "TrainStandardizer": ("lambdamodels.preprocessing.scalers", "TrainStandardizer"),
        "VarianceThresholdSelector": (
            "lambdamodels.preprocessing.selection",
            "VarianceThresholdSelector",
        ),
    },
)

__all__ = [
    "CategoricalFeatureEncoder",
    "IterativeImputer",
    "KNNImputer",
    "Log1pTransformer",
    "MinMaxScaler",
    "OneHotEncoder",
    "OrdinalEncoder",
    "PCATransformer",
    "PowerTransformer",
    "PreprocessingPipeline",
    "QuantileTransformer",
    "RobustScaler",
    "SelectKBestSelector",
    "SimpleImputer",
    "StandardScaler",
    "TrainStandardizer",
    "VarianceThresholdSelector",
]
