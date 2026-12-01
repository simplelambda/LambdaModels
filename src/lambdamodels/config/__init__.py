"""Unified typed and declarative JSON/YAML configuration for LambdaModels."""

from lambdamodels.config.codecs import DEFAULT_CODECS, CodecRegistry, ConfigCodec
from lambdamodels.config.loader import build_from_config, dump_config, parse_config
from lambdamodels.config.schema import (
    ComponentSpec,
    HiddenLayerConfig,
    MLPConfig,
    SubcomponentSpec,
    schema_from_callable,
    schema_from_dataclass,
)

__all__ = [
    "CodecRegistry",
    "ComponentSpec",
    "ConfigCodec",
    "DEFAULT_CODECS",
    "HiddenLayerConfig",
    "MLPConfig",
    "SubcomponentSpec",
    "build_from_config",
    "dump_config",
    "parse_config",
    "schema_from_callable",
    "schema_from_dataclass",
]
