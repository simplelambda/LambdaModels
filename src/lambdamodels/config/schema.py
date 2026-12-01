"""Canonical typed configuration objects and machine-readable JSON Schema generation."""

from __future__ import annotations

import copy
import dataclasses
import inspect
import json
import types
import typing
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, get_args, get_origin

from lambdamodels.core.errors import ConfigurationError


def _normalize_json_value(value: Any) -> Any:
    """Convert dataclasses, enums, tuples, and mappings into canonical JSON-compatible values."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Enum):
        return value.value
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            f.name: _normalize_json_value(getattr(value, f.name)) for f in dataclasses.fields(value)
        }
    if isinstance(value, Mapping):
        return {str(k): _normalize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize_json_value(v) for v in value]
    raise ConfigurationError(
        f"Configuration value of type {type(value).__name__!r} is not JSON/YAML serializable."
    )


def _validate_json_serializable(payload: Any) -> None:
    """Ensure a configuration mapping contains only finite JSON-safe values."""
    try:
        json.dumps(payload, allow_nan=False, sort_keys=True)
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(
            f"Configuration must be finite and JSON/YAML serializable: {exc}"
        ) from exc


@dataclass(frozen=True)
class ComponentSpec:
    """Declarative specification for any registered LambdaModels component.

    Supports both flat mapping form::

        {"type": "neural.mlp", "in_features": 32, "out_features": 2, ...}

    and explicit params form::

        {"type": "activation.leaky_relu", "params": {"negative_slope": 0.2}}
    """

    type: str
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.type, str) or not self.type.strip():
            raise ConfigurationError("ComponentSpec.type must be a non-empty string.")
        if not isinstance(self.params, Mapping):
            raise ConfigurationError("ComponentSpec.params must be a mapping.")
        normalized = _normalize_json_value(dict(self.params))
        _validate_json_serializable(normalized)
        object.__setattr__(self, "type", self.type.strip())
        object.__setattr__(self, "params", normalized)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> ComponentSpec:
        """Normalize a declarative mapping into a validated ComponentSpec."""
        if not isinstance(raw, Mapping):
            raise ConfigurationError("Component configuration must be a mapping.")
        comp_type = raw.get("type")
        if not isinstance(comp_type, str) or not comp_type.strip():
            raise ConfigurationError(
                "Declarative component config requires a non-empty 'type' key."
            )
        if "params" in raw and len(raw) == 2:
            params = raw["params"]
            if not isinstance(params, Mapping):
                raise ConfigurationError("'params' must be a mapping.")
            return cls(type=comp_type, params=dict(params))
        if "params" in raw:
            extra = {k: v for k, v in raw.items() if k not in {"type", "params"}}
            if not isinstance(raw["params"], Mapping):
                raise ConfigurationError("'params' must be a mapping.")
            merged = {**dict(raw["params"]), **extra}
            return cls(type=comp_type, params=merged)
        params = {k: v for k, v in raw.items() if k != "type"}
        return cls(type=comp_type, params=params)

    def to_dict(self, *, flat: bool = True) -> dict[str, Any]:
        """Serialize to canonical flat or nested JSON/YAML dictionary."""
        if flat and "type" not in self.params:
            return {"type": self.type, **copy.deepcopy(self.params)}
        return {"type": self.type, "params": copy.deepcopy(self.params)}


@dataclass(frozen=True)
class SubcomponentSpec:
    """Normalized specification for a nested activation/normalization/layer component."""

    name: str
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ConfigurationError("Subcomponent name must be a non-empty string.")
        normalized = _normalize_json_value(dict(self.params))
        _validate_json_serializable(normalized)
        object.__setattr__(self, "name", self.name.strip())
        object.__setattr__(self, "params", normalized)

    @classmethod
    def parse(cls, value: str | Mapping[str, Any] | SubcomponentSpec) -> SubcomponentSpec:
        """Accept string alias, mapping ``{type/name, ...}``, or SubcomponentSpec."""
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            return cls(name=value)
        if isinstance(value, Mapping):
            name = value.get("type") or value.get("name")
            if not isinstance(name, str) or not name.strip():
                raise ConfigurationError(
                    "Nested component mapping requires a non-empty 'type' or 'name' key."
                )
            if "params" in value and isinstance(value["params"], Mapping):
                extra = {k: v for k, v in value.items() if k not in {"type", "name", "params"}}
                params = {**dict(value["params"]), **extra}
            else:
                params = {k: v for k, v in value.items() if k not in {"type", "name"}}
            return cls(name=name, params=params)
        raise ConfigurationError(
            f"Unsupported nested component spec type {type(value).__name__!r}."
        )

    def to_dict(self) -> str | dict[str, Any]:
        """Return compact string when parameterless, else flat mapping."""
        if not self.params:
            return self.name
        return {"type": self.name, **copy.deepcopy(self.params)}


@dataclass(frozen=True)
class HiddenLayerConfig:
    """Structured per-layer configuration for dense neural networks (e.g. MLP)."""

    units: int
    activation: str | dict[str, Any] = "relu"
    normalization: str | dict[str, Any] = "identity"
    dropout: float = 0.0
    bias: bool | None = None
    residual: bool | None = None
    activation_kwargs: dict[str, Any] = field(default_factory=dict)
    normalization_kwargs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.units, bool) or not isinstance(self.units, int) or self.units < 1:
            raise ConfigurationError("HiddenLayerConfig.units must be a positive integer.")
        if isinstance(self.dropout, bool) or not isinstance(self.dropout, (int, float)):
            raise ConfigurationError("HiddenLayerConfig.dropout must be a float in [0, 1).")
        if not 0.0 <= float(self.dropout) < 1.0:
            raise ConfigurationError("HiddenLayerConfig.dropout must be in [0, 1).")
        if self.bias is not None and not isinstance(self.bias, bool):
            raise ConfigurationError("HiddenLayerConfig.bias must be a bool or None.")
        if self.residual is not None and not isinstance(self.residual, bool):
            raise ConfigurationError("HiddenLayerConfig.residual must be a bool or None.")
        act = SubcomponentSpec.parse(self.activation)
        norm = SubcomponentSpec.parse(self.normalization)
        merged_act_kwargs = {**act.params, **dict(self.activation_kwargs)}
        merged_norm_kwargs = {**norm.params, **dict(self.normalization_kwargs)}
        _validate_json_serializable(merged_act_kwargs)
        _validate_json_serializable(merged_norm_kwargs)
        object.__setattr__(self, "dropout", float(self.dropout))
        object.__setattr__(self, "activation", act.name)
        object.__setattr__(self, "normalization", norm.name)
        object.__setattr__(self, "activation_kwargs", merged_act_kwargs)
        object.__setattr__(self, "normalization_kwargs", merged_norm_kwargs)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> HiddenLayerConfig:
        """Construct a validated HiddenLayerConfig from a mapping."""
        if not isinstance(raw, Mapping):
            raise ConfigurationError("Each hidden_layers entry must be a mapping.")
        allowed = {f.name for f in dataclasses.fields(cls)}
        unknown = set(raw) - allowed
        if unknown:
            raise ConfigurationError(
                f"Unknown hidden layer parameter(s): {sorted(unknown)}.",
                unknown_fields=sorted(unknown),
            )
        if "units" not in raw:
            raise ConfigurationError("Hidden layer specification requires 'units'.")
        return cls(**dict(raw))

    def to_dict(self) -> dict[str, Any]:
        """Serialize to canonical JSON/YAML dictionary."""
        out: dict[str, Any] = {
            "units": self.units,
            "activation": (
                {"type": self.activation, **copy.deepcopy(self.activation_kwargs)}
                if self.activation_kwargs
                else self.activation
            ),
            "normalization": (
                {"type": self.normalization, **copy.deepcopy(self.normalization_kwargs)}
                if self.normalization_kwargs
                else self.normalization
            ),
            "dropout": self.dropout,
        }
        if self.bias is not None:
            out["bias"] = self.bias
        if self.residual is not None:
            out["residual"] = self.residual
        return out


@dataclass(frozen=True)
class MLPConfig:
    """Canonical typed configuration for ``neural.mlp``.

    Supports both detailed per-layer specifications via ``hidden_layers`` and
    convenient shorthand via ``hidden`` + ``activation`` + ``normalization`` + ``dropout``.
    ``hidden`` and ``hidden_layers`` are mutually exclusive.
    """

    in_features: int
    out_features: int
    hidden: int | list[int] | None = None
    hidden_layers: tuple[HiddenLayerConfig, ...] | None = None
    activation: str | dict[str, Any] | list[str | dict[str, Any]] | None = "relu"
    normalization: str | dict[str, Any] | list[str | dict[str, Any]] | None = "identity"
    dropout: float | list[float] | None = 0.0
    residual: bool = False
    activation_kwargs: dict[str, Any] | list[dict[str, Any]] | None = None
    normalization_kwargs: dict[str, Any] | list[dict[str, Any]] | None = None
    bias: bool = True
    output_bias: bool | None = None

    def __post_init__(self) -> None:
        if (
            isinstance(self.in_features, bool)
            or not isinstance(self.in_features, int)
            or self.in_features < 1
        ):
            raise ConfigurationError("in_features must be a positive integer.")
        if (
            isinstance(self.out_features, bool)
            or not isinstance(self.out_features, int)
            or self.out_features < 1
        ):
            raise ConfigurationError("out_features must be a positive integer.")
        if self.hidden is not None and self.hidden_layers is not None:
            raise ConfigurationError(
                "Specify either 'hidden' or 'hidden_layers', not both.",
                code="MUTUALLY_EXCLUSIVE_OPTIONS",
            )
        if not isinstance(self.residual, bool):
            raise ConfigurationError("residual must be a boolean.")
        if not isinstance(self.bias, bool):
            raise ConfigurationError("bias must be a boolean.")
        if self.output_bias is not None and not isinstance(self.output_bias, bool):
            raise ConfigurationError("output_bias must be a boolean or None.")

        if self.hidden_layers is not None:
            normalized_layers = tuple(
                layer
                if isinstance(layer, HiddenLayerConfig)
                else HiddenLayerConfig.from_mapping(layer)
                for layer in self.hidden_layers
            )
            object.__setattr__(self, "hidden_layers", normalized_layers)
        else:
            layers = self._expand_shorthand()
            object.__setattr__(self, "hidden_layers", layers)

    def _expand_shorthand(self) -> tuple[HiddenLayerConfig, ...]:
        hidden = self.hidden
        if hidden is None:
            sizes: list[int] = []
        elif isinstance(hidden, int) and not isinstance(hidden, bool):
            if hidden < 0:
                raise ConfigurationError("hidden must be non-negative when given as a count.")
            if hidden == 0:
                sizes = []
            else:
                sizes = [
                    round(
                        self.in_features + (self.out_features - self.in_features) * i / (hidden + 1)
                    )
                    for i in range(1, hidden + 1)
                ]
        elif isinstance(hidden, Sequence) and not isinstance(hidden, (str, bytes)):
            sizes = list(hidden)
        else:
            raise ConfigurationError("hidden must be an int, a sequence of ints, or None.")

        if any(isinstance(s, bool) or not isinstance(s, int) or s < 1 for s in sizes):
            raise ConfigurationError("Every hidden layer size must be a positive integer.")

        n_hidden = len(sizes)
        acts = self._broadcast(self.activation, "relu", n_hidden, "activation")
        norms = self._broadcast(self.normalization, "identity", n_hidden, "normalization")
        drops = self._broadcast_float(self.dropout, 0.0, n_hidden, "dropout")
        act_kw = self._broadcast_dict(self.activation_kwargs, n_hidden, "activation_kwargs")
        norm_kw = self._broadcast_dict(self.normalization_kwargs, n_hidden, "normalization_kwargs")

        return tuple(
            HiddenLayerConfig(
                units=sizes[i],
                activation=acts[i],
                normalization=norms[i],
                dropout=drops[i],
                activation_kwargs=act_kw[i],
                normalization_kwargs=norm_kw[i],
            )
            for i in range(n_hidden)
        )

    @staticmethod
    def _broadcast(value: Any, default: Any, count: int, name: str) -> list[Any]:
        if value is None:
            return [default] * count
        if isinstance(value, (str, Mapping, SubcomponentSpec)):
            return [value] * count
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            items = list(value)
            if len(items) != count:
                raise ConfigurationError(f"{name} must contain exactly {count} values.")
            return items
        raise ConfigurationError(f"Invalid {name} specification.")

    @staticmethod
    def _broadcast_float(value: Any, default: float, count: int, name: str) -> list[float]:
        if value is None:
            return [default] * count
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return [float(value)] * count
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            items = [float(v) for v in value]
            if len(items) != count:
                raise ConfigurationError(f"{name} must contain exactly {count} values.")
            return items
        raise ConfigurationError(f"Invalid {name} specification.")

    @staticmethod
    def _broadcast_dict(value: Any, count: int, name: str) -> list[dict[str, Any]]:
        if value is None:
            return [{} for _ in range(count)]
        if isinstance(value, Mapping):
            return [dict(value) for _ in range(count)]
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            items = [dict(v) for v in value]
            if len(items) != count:
                raise ConfigurationError(f"{name} must contain exactly {count} values.")
            return items
        raise ConfigurationError(f"Invalid {name} specification.")

    @property
    def resolved_layers(self) -> tuple[HiddenLayerConfig, ...]:
        """Return the resolved per-layer configurations."""
        assert self.hidden_layers is not None
        return self.hidden_layers

    def to_dict(self) -> dict[str, Any]:
        """Serialize to canonical declarative representation."""
        result: dict[str, Any] = {
            "type": "neural.mlp",
            "in_features": self.in_features,
            "out_features": self.out_features,
            "hidden_layers": [layer.to_dict() for layer in self.resolved_layers],
            "residual": self.residual,
            "bias": self.bias,
        }
        if self.output_bias is not None:
            result["output_bias"] = self.output_bias
        return result

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> MLPConfig:
        """Construct a validated MLPConfig from a declarative mapping."""
        data = {k: v for k, v in raw.items() if k != "type"}
        allowed = {f.name for f in dataclasses.fields(cls)}
        unknown = set(data) - allowed
        if unknown:
            raise ConfigurationError(
                f"Unknown MLP configuration parameter(s): {sorted(unknown)}.",
                unknown_fields=sorted(unknown),
            )
        return cls(**data)


def _annotation_to_json_schema(annotation: Any) -> dict[str, Any]:
    """Convert a Python type annotation into a JSON Schema fragment."""
    if annotation is inspect.Parameter.empty or annotation is Any:
        return {}
    if annotation is bool:
        return {"type": "boolean"}
    if annotation is int:
        return {"type": "integer"}
    if annotation is float:
        return {"type": "number"}
    if annotation is str:
        return {"type": "string"}
    if annotation is type(None):
        return {"type": "null"}
    if isinstance(annotation, type) and issubclass(annotation, Enum):
        return {"enum": [member.value for member in annotation]}
    if isinstance(annotation, type) and dataclasses.is_dataclass(annotation):
        return schema_from_dataclass(annotation)

    origin = get_origin(annotation)
    args = get_args(annotation)

    if origin is typing.Literal:
        return {"enum": list(args)}
    if origin in (list, tuple, Sequence):
        if args:
            item_schema = _annotation_to_json_schema(args[0])
            return {"type": "array", "items": item_schema} if item_schema else {"type": "array"}
        return {"type": "array"}
    if origin in (dict, Mapping):
        return {"type": "object"}
    if origin in (typing.Union, types.UnionType):
        if Any in args:
            return {}
        sub = [_annotation_to_json_schema(a) for a in args]
        non_empty = [s for s in sub if s]
        if not non_empty:
            return {}
        if len(non_empty) == 1:
            return non_empty[0]
        return {"anyOf": non_empty}
    return {}


def schema_from_dataclass(cls: type[Any]) -> dict[str, Any]:
    """Generate a JSON Schema (Draft 2020-12) directly from a dataclass definition."""
    if not dataclasses.is_dataclass(cls):
        raise TypeError(f"{cls!r} is not a dataclass.")
    try:
        hints = typing.get_type_hints(cls)
    except Exception:
        hints = {}
    properties: dict[str, Any] = {}
    required: list[str] = []
    for f in dataclasses.fields(cls):
        prop = _annotation_to_json_schema(hints.get(f.name, f.type))
        has_default = (
            f.default is not dataclasses.MISSING or f.default_factory is not dataclasses.MISSING
        )
        if not has_default:
            required.append(f.name)
        elif f.default is not dataclasses.MISSING:
            try:
                encoded = _normalize_json_value(f.default)
                _validate_json_serializable(encoded)
                prop = {**prop, "default": encoded}
            except ConfigurationError:
                pass
        properties[f.name] = prop
    schema: dict[str, Any] = {
        "type": "object",
        "properties": properties,
        "additionalProperties": False,
    }
    if required:
        schema["required"] = required
    return schema


def schema_from_callable(target: Any) -> dict[str, Any]:
    """Generate a JSON Schema directly from a class constructor or callable signature."""
    sig = inspect.signature(target)
    try:
        hint_target = getattr(target, "__init__", target) if isinstance(target, type) else target
        hints = typing.get_type_hints(hint_target)
    except Exception:
        hints = {}
    properties: dict[str, Any] = {}
    required: list[str] = []
    has_var_kw = False
    for name, param in sig.parameters.items():
        if name == "self":
            continue
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            has_var_kw = True
            continue
        if param.kind == inspect.Parameter.VAR_POSITIONAL:
            continue
        prop = _annotation_to_json_schema(hints.get(name, param.annotation))
        if param.default is inspect.Parameter.empty:
            required.append(name)
        else:
            try:
                encoded = _normalize_json_value(param.default)
                _validate_json_serializable(encoded)
                prop = {**prop, "default": encoded}
            except ConfigurationError:
                pass
        properties[name] = prop
    schema: dict[str, Any] = {
        "type": "object",
        "properties": properties,
        "additionalProperties": has_var_kw,
    }
    if required:
        schema["required"] = required
    return schema
