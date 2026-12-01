"""Portable component factories and activation/normalization alias registry."""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from typing import Any

from lambdamodels.core.errors import ConfigurationError, ContractError
from lambdamodels.registry.catalog import _normalize_alias, default_catalog


class ComponentFactory:
    """Portable class/kwargs factory that instantiates fresh independent module state per build.

    For normalizations, ``build(features=...)`` supplies the receiving layer's feature count
    and rejects dimension keys in ``kwargs``.
    """

    DIMENSIONS = frozenset({"features", "num_features", "num_channels", "normalized_shape"})

    def __init__(
        self,
        operation: str,
        kind: str,
        kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        if not isinstance(operation, str) or not operation.strip():
            raise ConfigurationError("ComponentFactory.operation must be a non-empty string.")
        if not isinstance(kind, str) or not kind.strip():
            raise ConfigurationError("ComponentFactory.kind must be a non-empty string.")
        self.operation = operation.strip()
        self.kind = kind.strip()
        self._kwargs = copy.deepcopy(dict(kwargs or {}))
        try:
            json.dumps(self.to_dict(), allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ConfigurationError(
                f"ComponentFactory kwargs must be JSON-serializable: {exc}"
            ) from exc
        if self.kind == "normalization" and self.DIMENSIONS.intersection(self._kwargs):
            raise ContractError(
                "RECEIVER_DIMENSION",
                "Normalization dimensions belong to the receiving layer, not the factory spec.",
            )

    @property
    def kwargs(self) -> dict[str, Any]:
        return copy.deepcopy(self._kwargs)

    def component_type(self) -> type[Any]:
        """Resolve the underlying component class lazily."""
        if self.kind == "activation":
            return ComponentRegistry.resolve_activation(self.operation)
        if self.kind == "normalization":
            return ComponentRegistry.resolve_normalization(self.operation)
        target = default_catalog().resolve_target(self.operation, category=self.kind)
        if not isinstance(target, type):
            raise ContractError(
                "INVALID_CONTRACT", f"{self.operation!r} did not resolve to a class."
            )
        return target

    def build(self, *, features: int | None = None) -> Any:
        """Instantiate a fresh component with independent parameters."""
        selected = self.component_type()
        if self.kind == "normalization":
            if type(features) is not int or features < 1:
                raise ContractError(
                    "RECEIVER_DIMENSION", "Receiving features must be a positive int."
                )
            return selected(features, **self.kwargs)
        if features is not None:
            raise ContractError("INVALID_PARAMETERS", "features is only valid for normalization.")
        return selected(**self.kwargs)

    def to_dict(self) -> dict[str, Any]:
        return {
            "factory_version": 1,
            "operation": self.operation,
            "kind": self.kind,
            "kwargs": copy.deepcopy(self._kwargs),
            "instance_policy": "new-per-build",
        }


class ComponentRegistry:
    """Case-insensitive alias resolution for activation and normalization classes.

    Provides seamless interoperability for both direct Python class arguments
    and declarative string aliases (e.g. ``"gelu"``, ``"layer_norm"``, ``"rms_norm"``),
    while keeping heavy PyTorch imports strictly lazy until resolution.
    """

    _custom_activations: dict[str, type[Any]] = {}
    _custom_normalizations: dict[str, type[Any]] = {}

    @classmethod
    def register_activation(
        cls,
        name: str,
        component: type[Any],
        *,
        replace: bool = False,
    ) -> None:
        """Register a custom activation alias, rejecting accidental replacement."""
        from lambdamodels.activations.base import Activation

        key = cls._key(name)
        if not isinstance(replace, bool):
            raise TypeError("replace must be a boolean.")
        cls._validate_component(component, Activation, "activation")
        if (key in cls._custom_activations or cls._in_catalog(key, "activation")) and not replace:
            raise ValueError(
                f"Activation alias {name!r} is already registered; pass replace=True explicitly."
            )
        cls._custom_activations[key] = component

    @classmethod
    def register_normalization(
        cls,
        name: str,
        component: type[Any],
        *,
        replace: bool = False,
    ) -> None:
        """Register a custom normalization alias, rejecting accidental replacement."""
        from lambdamodels.normalizations.Normalization import Normalization

        key = cls._key(name)
        if not isinstance(replace, bool):
            raise TypeError("replace must be a boolean.")
        cls._validate_component(component, Normalization, "normalization")
        if (
            key in cls._custom_normalizations or cls._in_catalog(key, "normalization")
        ) and not replace:
            raise ValueError(
                f"Normalization alias {name!r} is already registered; pass replace=True explicitly."
            )
        cls._custom_normalizations[key] = component

    @classmethod
    def resolve_activation(cls, spec: type[Any] | str) -> type[Any]:
        """Resolve an activation class from a Python class or string alias."""
        from lambdamodels.activations.base import Activation

        if not isinstance(spec, str):
            cls._validate_component(spec, Activation, "activation")
            return spec
        key = cls._key(spec)
        if key in cls._custom_activations:
            return cls._custom_activations[key]
        target = default_catalog().resolve_target(spec, category="activation")
        assert isinstance(target, type)
        return target

    @classmethod
    def resolve_normalization(cls, spec: type[Any] | str) -> type[Any]:
        """Resolve a normalization class from a Python class or string alias."""
        from lambdamodels.normalizations.Normalization import Normalization

        if not isinstance(spec, str):
            cls._validate_component(spec, Normalization, "normalization")
            return spec
        key = cls._key(spec)
        if key in cls._custom_normalizations:
            return cls._custom_normalizations[key]
        target = default_catalog().resolve_target(spec, category="normalization")
        assert isinstance(target, type)
        return target

    @classmethod
    def aliases(cls, kind: str) -> dict[str, str]:
        """Return built-in and custom aliases mapped to ``module:Class`` strings."""
        if kind not in {"activation", "normalization"}:
            raise ValueError("Component aliases support 'activation' or 'normalization'.")
        out: dict[str, str] = {}
        for desc in default_catalog().list(category=kind):
            target_str = (
                desc.target
                if isinstance(desc.target, str)
                else f"{desc.target.__module__}:{desc.target.__name__}"
            )
            for alias in desc.aliases:
                out[_normalize_alias(alias)] = target_str
            out[_normalize_alias(desc.name)] = target_str
        custom = cls._custom_activations if kind == "activation" else cls._custom_normalizations
        for k, v in custom.items():
            out[k] = f"{v.__module__}:{v.__name__}"
        return out

    @classmethod
    def _in_catalog(cls, key: str, category: str) -> bool:
        try:
            default_catalog().describe(key, category=category)
            return True
        except Exception:
            return False

    @staticmethod
    def _key(name: str) -> str:
        if not isinstance(name, str):
            raise TypeError("Component aliases must be strings.")
        key = _normalize_alias(name)
        if not key:
            raise ValueError("Component aliases cannot be empty.")
        return key

    @staticmethod
    def _validate_component(component: object, expected_base: type[Any], label: str) -> None:
        if not isinstance(component, type) or not issubclass(component, expected_base):
            raise TypeError(
                f"{label.capitalize()} components must subclass "
                f"{expected_base.__module__}.{expected_base.__name__}."
            )
