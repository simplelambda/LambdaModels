"""Backend-neutral taxonomy, intrinsic capabilities, and instance-level effective capabilities."""

from __future__ import annotations

import importlib.util
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any


class BackendKind(str, Enum):
    """Computational backend executing a component."""

    PYTORCH = "pytorch"
    SCIKIT_LEARN = "scikit-learn"
    NUMPY = "numpy"
    SCIPY = "scipy"
    POT = "pot"
    XGBOOST = "xgboost"
    LIGHTGBM = "lightgbm"
    CATBOOST = "catboost"
    PYTHON = "python"


class LearningMechanism(str, Enum):
    """How a component acquires or updates state."""

    GRADIENT_BASED = "gradient_based"
    SELF_FITTING = "self_fitting"
    UNSUPERVISED_FITTING = "unsupervised_fitting"
    CALIBRATION = "calibration"
    STATELESS = "stateless"


class ModelFamily(str, Enum):
    """Architectural or algorithmic family."""

    DENSE = "dense"
    TABULAR = "tabular"
    GRAPH = "graph"
    EQUIVARIANT = "equivariant"
    VISION = "vision"
    SEQUENCE = "sequence"
    SETS = "sets"
    DIFFERENTIABLE_TREES = "differentiable_trees"
    COMPOSITION = "composition"
    GENERATIVE = "generative"
    SCIENTIFIC = "scientific"
    CLASSICAL = "classical"
    CLUSTERING = "clustering"
    PREPROCESSING = "preprocessing"
    DISTANCE = "distance"
    OPTIMAL_TRANSPORT = "optimal_transport"
    KERNEL = "kernel"
    SIMILARITY = "similarity"
    TOPOLOGY = "topology"
    UNCERTAINTY = "uncertainty"
    ACTIVATION = "activation"
    NORMALIZATION = "normalization"
    POOLING = "pooling"
    ENCODING = "encoding"
    REGULARIZATION = "regularization"
    LAYER = "layer"
    TRANSFORM = "transform"
    HEAD = "head"


@dataclass(frozen=True)
class CapabilityProfile:
    """Intrinsic catalogue-level capabilities declared without instantiating a component."""

    differentiable: bool = False
    supports_fit: bool = False
    supports_partial_fit: bool = False
    supports_forward: bool = False
    supports_predict: bool = False
    supports_predict_proba: bool = False
    supports_transform: bool = False
    supports_inverse_transform: bool = False
    supports_cluster: bool = False
    supports_out_of_sample_predict: bool = False
    supports_sample: bool = False
    supports_gpu: bool = False
    supports_sample_weight: bool = False
    supports_precomputed_distance: bool = False
    supports_missing_values: bool = False
    stateful: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary of intrinsic capabilities."""
        return asdict(self)


@dataclass(frozen=True)
class EffectiveCapabilities:
    """Four-layer runtime capability report for a live component instance.

    Distinguishes:
    1. ``intrinsic``: architectural/algorithmic capabilities.
    2. ``config_dependent``: capabilities gated by current configuration (e.g. ``SVC(probability=True)``).
    3. ``state_dependent``: capabilities gated by learned state (e.g. fitted vs unfitted).
    4. ``environment_dependent``: capabilities gated by installed packages and hardware (e.g. CUDA).
    """

    intrinsic: dict[str, bool]
    config_dependent: dict[str, bool]
    state_dependent: dict[str, bool]
    environment_dependent: dict[str, bool]

    def can(self, operation: str) -> bool:
        """Return True if ``operation`` is currently executable on this instance."""
        if operation in self.state_dependent and not self.state_dependent[operation]:
            return False
        if operation in self.config_dependent:
            return self.config_dependent[operation]
        return self.intrinsic.get(operation, False)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _cuda_available_without_initializing() -> bool:
    if importlib.util.find_spec("torch") is None:
        return False
    import sys

    if "torch" not in sys.modules:
        return False
    torch = sys.modules["torch"]
    return bool(torch.cuda.is_available())


def describe_capabilities(instance: Any) -> EffectiveCapabilities:
    """Compute effective capabilities for any live LambdaModels component instance."""
    if hasattr(instance, "effective_capabilities") and callable(instance.effective_capabilities):
        return instance.effective_capabilities()

    raw_caps = getattr(instance, "capabilities", None)
    if isinstance(raw_caps, CapabilityProfile):
        intrinsic = {k: bool(v) for k, v in raw_caps.to_dict().items()}
    elif isinstance(raw_caps, dict):
        intrinsic = {k: bool(v) for k, v in raw_caps.items() if isinstance(v, bool)}
    else:
        intrinsic = {
            "supports_forward": callable(getattr(instance, "forward", None)),
            "supports_fit": callable(getattr(instance, "fit", None)),
            "supports_predict": callable(getattr(instance, "predict", None)),
            "supports_predict_proba": callable(getattr(instance, "predict_proba", None)),
            "supports_transform": callable(getattr(instance, "transform", None)),
            "supports_cluster": callable(getattr(instance, "cluster", None)),
        }

    is_fitted = bool(getattr(instance, "is_fitted", True))
    config_dep: dict[str, bool] = {
        "predict_proba": callable(getattr(instance, "predict_proba", None)),
        "inverse_transform": callable(getattr(instance, "inverse_transform", None)),
        "out_of_sample_predict": bool(
            getattr(raw_caps, "supports_out_of_sample_predict", False)
            or getattr(raw_caps, "supports_predict", False)
        ),
    }
    state_dep: dict[str, bool] = {
        "is_fitted": is_fitted,
        "predict": is_fitted
        if intrinsic.get("supports_fit", False)
        else intrinsic.get("supports_predict", False),
        "predict_proba": is_fitted and config_dep["predict_proba"],
        "transform": is_fitted
        if intrinsic.get("supports_fit", False)
        else intrinsic.get("supports_transform", False),
    }
    env_dep: dict[str, bool] = {
        "cuda_available": _cuda_available_without_initializing()
        if intrinsic.get("supports_gpu", False)
        else False,
    }
    return EffectiveCapabilities(
        intrinsic=intrinsic,
        config_dependent=config_dep,
        state_dependent=state_dep,
        environment_dependent=env_dep,
    )
