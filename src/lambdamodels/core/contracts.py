"""Backend-neutral Python protocols for LambdaModels components."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class Configurable(Protocol):
    """Protocol for components exposing canonical configuration export."""

    def get_config(self) -> dict[str, Any]:
        """Return a JSON/YAML-serializable configuration dictionary."""
        ...


@runtime_checkable
class NativeNeuralModuleProtocol(Protocol):
    """Minimal protocol satisfied by any native ``torch.nn.Module`` without LambdaModels inheritance."""

    def forward(self, *args: Any, **kwargs: Any) -> Any: ...

    def parameters(self, recurse: bool = True) -> Any: ...

    def state_dict(self, *args: Any, **kwargs: Any) -> Any: ...

    def load_state_dict(self, state_dict: Any, strict: bool = True) -> Any: ...

    def train(self, mode: bool = True) -> Any: ...

    def eval(self) -> Any: ...


@runtime_checkable
class NeuralModelProtocol(NativeNeuralModuleProtocol, Protocol):
    """Protocol for LambdaModels neural models exposing convenience inspection and freezing helpers."""

    def predict(self, *args: Any, **kwargs: Any) -> Any: ...

    def num_parameters(self, trainable_only: bool = False) -> int: ...

    def freeze(self, selector: Any = None) -> Any: ...

    def unfreeze(self, selector: Any = None) -> Any: ...

    def parameter_groups(self, *args: Any, **kwargs: Any) -> dict[str, tuple[Any, ...]]: ...


@runtime_checkable
class EstimatorProtocol(Protocol):
    """Protocol for self-fitting classical estimators."""

    def fit(self, X: Any, y: Any = None, **kwargs: Any) -> Any: ...

    def get_params(self, deep: bool = True) -> dict[str, Any]: ...

    def set_params(self, **params: Any) -> Any: ...


@runtime_checkable
class PredictorProtocol(Protocol):
    """Protocol for models producing point predictions."""

    def predict(self, X: Any) -> Any: ...


@runtime_checkable
class ClassifierProtocol(EstimatorProtocol, PredictorProtocol, Protocol):
    """Protocol for classification estimators (does not require ``predict_proba``)."""


@runtime_checkable
class ProbabilisticClassifierProtocol(ClassifierProtocol, Protocol):
    """Protocol for classification estimators that also expose calibrated/uncalibrated class probabilities."""

    def predict_proba(self, X: Any) -> Any: ...


@runtime_checkable
class RegressorProtocol(EstimatorProtocol, PredictorProtocol, Protocol):
    """Protocol for regression estimators."""


@runtime_checkable
class TransformerProtocol(Protocol):
    """Protocol for stateful or stateless feature transformers."""

    def fit(self, X: Any, y: Any = None, **kwargs: Any) -> Any: ...

    def transform(self, X: Any) -> Any: ...


@runtime_checkable
class ClustererProtocol(Protocol):
    """Protocol for clustering algorithms returning normalized results."""

    def cluster(self, features: Any) -> Any: ...


@runtime_checkable
class GenerativeProtocol(Protocol):
    """Protocol for generative models capable of drawing samples."""

    def sample(self, *args: Any, **kwargs: Any) -> Any: ...


@runtime_checkable
class DistanceOperatorProtocol(Protocol):
    """Protocol for vector or structured distance/dissimilarity operators."""

    def __call__(self, *args: Any, **kwargs: Any) -> Any: ...


@runtime_checkable
class KernelOperatorProtocol(Protocol):
    """Protocol for kernel operators."""

    def __call__(self, x: Any, y: Any | None = None) -> Any: ...


@runtime_checkable
class SimilarityOperatorProtocol(Protocol):
    """Protocol for similarity operators."""

    def __call__(self, x: Any, y: Any) -> Any: ...
