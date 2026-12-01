"""Calibration, conformal intervals, empirical null testing, and bootstrap diagnostics."""

from __future__ import annotations

from typing import TYPE_CHECKING

from lambdamodels.core.lazy import LazyExports

if TYPE_CHECKING:
    from lambdamodels.uncertainty.bootstrap import bootstrap_quantile, bootstrap_statistic
    from lambdamodels.uncertainty.BootstrapResult import BootstrapResult
    from lambdamodels.uncertainty.CalibrationResult import CalibrationResult
    from lambdamodels.uncertainty.ConformalPredictionInterval import ConformalPredictionInterval
    from lambdamodels.uncertainty.EmpiricalNullCalibrator import EmpiricalNullCalibrator
    from lambdamodels.uncertainty.TemperatureScaler import TemperatureScaler

LazyExports.install(
    __name__,
    {
        "BootstrapResult": ("lambdamodels.uncertainty.BootstrapResult", "BootstrapResult"),
        "CalibrationResult": ("lambdamodels.uncertainty.CalibrationResult", "CalibrationResult"),
        "ConformalPredictionInterval": (
            "lambdamodels.uncertainty.ConformalPredictionInterval",
            "ConformalPredictionInterval",
        ),
        "EmpiricalNullCalibrator": (
            "lambdamodels.uncertainty.EmpiricalNullCalibrator",
            "EmpiricalNullCalibrator",
        ),
        "TemperatureScaler": ("lambdamodels.uncertainty.TemperatureScaler", "TemperatureScaler"),
        "bootstrap_quantile": ("lambdamodels.uncertainty.bootstrap", "bootstrap_quantile"),
        "bootstrap_statistic": ("lambdamodels.uncertainty.bootstrap", "bootstrap_statistic"),
    },
)

__all__ = [
    "BootstrapResult",
    "CalibrationResult",
    "ConformalPredictionInterval",
    "EmpiricalNullCalibrator",
    "TemperatureScaler",
    "bootstrap_quantile",
    "bootstrap_statistic",
]
