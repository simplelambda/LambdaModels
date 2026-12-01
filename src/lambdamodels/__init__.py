"""LambdaModels — General scientific modelling library for the SimpleLambda ecosystem."""

from __future__ import annotations

from lambdamodels._version import VERSION as __version__
from lambdamodels.config import (
    CodecRegistry,
    ComponentSpec,
    ConfigCodec,
    HiddenLayerConfig,
    MLPConfig,
    SubcomponentSpec,
    build_from_config,
    dump_config,
    parse_config,
)
from lambdamodels.core import (
    BackendKind,
    CapabilityProfile,
    ConfigurationError,
    ContractError,
    LambdaModelsError,
    LazyExports,
    LearningMechanism,
    MissingDependencyError,
    ModelFamily,
    PersistenceError,
    UnknownComponentError,
)
from lambdamodels.registry import (
    ComponentCatalog,
    ComponentDescriptor,
    ComponentFactory,
    ComponentRegistry,
    ScientificReference,
    default_catalog,
)

LazyExports.install(
    __name__,
    {
        "activations": ("lambdamodels.activations", None),
        "clustering": ("lambdamodels.clustering", None),
        "conformance": ("lambdamodels.conformance", None),
        "distances": ("lambdamodels.distances", None),
        "encodings": ("lambdamodels.encodings", None),
        "kernels": ("lambdamodels.kernels", None),
        "layers": ("lambdamodels.layers", None),
        "models": ("lambdamodels.models", None),
        "normalizations": ("lambdamodels.normalizations", None),
        "optimal_transport": ("lambdamodels.optimal_transport", None),
        "persistence": ("lambdamodels.persistence", None),
        "pooling": ("lambdamodels.pooling", None),
        "preprocessing": ("lambdamodels.preprocessing", None),
        "regularization": ("lambdamodels.regularization", None),
        "similarities": ("lambdamodels.similarities", None),
        "topology": ("lambdamodels.topology", None),
        "transforms": ("lambdamodels.transforms", None),
        "uncertainty": ("lambdamodels.uncertainty", None),
    },
)

__all__ = [
    "BackendKind",
    "CapabilityProfile",
    "CodecRegistry",
    "ComponentCatalog",
    "ComponentDescriptor",
    "ComponentFactory",
    "ComponentRegistry",
    "ComponentSpec",
    "ConfigCodec",
    "ConfigurationError",
    "ContractError",
    "HiddenLayerConfig",
    "LambdaModelsError",
    "LearningMechanism",
    "MLPConfig",
    "MissingDependencyError",
    "ModelFamily",
    "PersistenceError",
    "ScientificReference",
    "SubcomponentSpec",
    "UnknownComponentError",
    "__version__",
    "build_from_config",
    "default_catalog",
    "dump_config",
    "parse_config",
]
