"""Discoverable component catalogue, backend-independent validation, and recursive composition."""

from __future__ import annotations

import copy
import dataclasses
import importlib
import importlib.metadata
import inspect
import json
from collections.abc import Callable, Mapping
from importlib.resources import files
from typing import Any

from lambdamodels.config.schema import (
    ComponentSpec,
    schema_from_callable,
    schema_from_dataclass,
)
from lambdamodels.config.validators import validate_static_semantics
from lambdamodels.core.capabilities import BackendKind, ModelFamily
from lambdamodels.core.errors import (
    ConfigurationError,
    MissingDependencyError,
    UnknownComponentError,
)
from lambdamodels.registry.descriptor import ComponentDescriptor

_EXTRA_FOR_PACKAGE: dict[str, str] = {
    "torch": "neural",
    "scikit-learn": "classical",
    "sklearn": "classical",
    "scipy": "optimal-transport",
    "POT": "optimal-transport",
    "ot": "optimal-transport",
    "xgboost": "boosting",
    "lightgbm": "boosting",
    "catboost": "boosting",
    "safetensors": "persistence",
    "skops": "persistence",
}


_BUILTIN_SCHEMAS_CACHE: dict[str, dict[str, Any]] | None = None


def _load_builtin_schemas() -> dict[str, dict[str, Any]]:
    global _BUILTIN_SCHEMAS_CACHE
    if _BUILTIN_SCHEMAS_CACHE is None:
        try:
            raw = (
                files("lambdamodels.registry")
                .joinpath("builtin_schemas.json")
                .read_text(encoding="utf-8")
            )
            payload = json.loads(raw)
            _BUILTIN_SCHEMAS_CACHE = dict(payload.get("schemas", {}))
        except Exception:
            _BUILTIN_SCHEMAS_CACHE = {}
    return _BUILTIN_SCHEMAS_CACHE


def _normalize_alias(value: str) -> str:
    return value.strip().casefold().replace("_", "").replace("-", "")


class ComponentCatalog:
    """Central discoverable registry for models, layers, operators, and preprocessors.

    Listing, filtering, describing, static schema inspection, and static semantic
    validation operate strictly on metadata and never import optional backends
    such as PyTorch or scikit-learn.
    """

    def __init__(self) -> None:
        self._descriptors: dict[str, ComponentDescriptor] = {}
        self._aliases: dict[str, list[str]] = {}
        self._entry_points_loaded = False

    def register(self, descriptor: ComponentDescriptor, *, replace: bool = False) -> None:
        """Register a component descriptor explicitly (rejects silent overwrites)."""
        if not isinstance(descriptor, ComponentDescriptor):
            raise TypeError("descriptor must be a ComponentDescriptor.")
        if not descriptor.id or not descriptor.id.strip():
            raise ConfigurationError("ComponentDescriptor.id must be a non-empty string.")
        if descriptor.id in self._descriptors and not replace:
            raise ConfigurationError(
                f"Component {descriptor.id!r} is already registered; pass replace=True explicitly.",
                code="DUPLICATE_COMPONENT",
            )
        if descriptor.id in self._descriptors and replace:
            old = self._descriptors[descriptor.id]
            for alias in (old.id, old.name, *old.aliases):
                key = _normalize_alias(alias)
                if key in self._aliases:
                    self._aliases[key] = [cid for cid in self._aliases[key] if cid != old.id]
                    if not self._aliases[key]:
                        del self._aliases[key]

        self._descriptors[descriptor.id] = descriptor
        for alias in (descriptor.id, descriptor.name, *descriptor.aliases):
            key = _normalize_alias(alias)
            bucket = self._aliases.setdefault(key, [])
            if descriptor.id not in bucket:
                bucket.append(descriptor.id)

    def discover_entry_points(self, group: str = "lambdamodels.components") -> int:
        """Load component descriptors exposed by installed Python package entry points."""
        count = 0
        eps = importlib.metadata.entry_points(group=group)
        for ep in eps:
            provider = ep.load()
            items = provider() if callable(provider) else provider
            if isinstance(items, ComponentDescriptor):
                items = [items]
            for descriptor in items:
                if (
                    isinstance(descriptor, ComponentDescriptor)
                    and descriptor.id not in self._descriptors
                ):
                    self.register(descriptor)
                    count += 1
        self._entry_points_loaded = True
        return count

    def list(
        self,
        *,
        category: str | None = None,
        family: ModelFamily | str | None = None,
        backend: BackendKind | str | None = None,
        capability: str | None = None,
        dependency: str | None = None,
        implementation_status: str | None = None,
        search: str | None = None,
    ) -> list[ComponentDescriptor]:
        """List and filter registered descriptors without importing heavy backends."""
        family_val = family.value if isinstance(family, ModelFamily) else family
        backend_val = backend.value if isinstance(backend, BackendKind) else backend
        query = search.casefold().strip() if search else None

        results: list[ComponentDescriptor] = []
        for desc in sorted(self._descriptors.values(), key=lambda d: d.id):
            if category is not None and desc.category != category:
                continue
            if family_val is not None and desc.family.value != family_val:
                continue
            if backend_val is not None and desc.backend.value != backend_val:
                continue
            if dependency is not None and dependency not in desc.optional_dependencies:
                continue
            if (
                implementation_status is not None
                and desc.implementation_status != implementation_status
            ):
                continue
            if capability is not None:
                cap_dict = desc.capabilities.to_dict()
                if not cap_dict.get(capability, False):
                    continue
            if query is not None:
                haystack = " ".join(
                    (desc.id, desc.name, desc.description, desc.category, *desc.aliases)
                ).casefold()
                if query not in haystack:
                    continue
            results.append(desc)
        return results

    def describe(
        self,
        identifier: str,
        *,
        category: str | None = None,
    ) -> ComponentDescriptor:
        """Return the descriptor for an exact ID or unambiguous alias."""
        if not isinstance(identifier, str) or not identifier.strip():
            raise UnknownComponentError(str(identifier))
        raw = identifier.strip()
        if raw in self._descriptors:
            desc = self._descriptors[raw]
            if category is None or desc.category == category:
                return desc
        key = _normalize_alias(raw)
        candidates = list(self._aliases.get(key, ()))
        if category is not None:
            candidates = [cid for cid in candidates if self._descriptors[cid].category == category]
        if not candidates:
            raise UnknownComponentError(identifier, category=category)
        if len(candidates) > 1:
            raise ConfigurationError(
                f"Ambiguous component identifier {identifier!r}; matches: {candidates}.",
                code="AMBIGUOUS_COMPONENT",
                candidates=candidates,
            )
        return self._descriptors[candidates[0]]

    def resolve_target(
        self,
        identifier: str,
        *,
        category: str | None = None,
    ) -> Callable[..., Any]:
        """Import and return the Python class or factory for a registered component."""
        desc = self.describe(identifier, category=category)
        if callable(desc.target):
            return desc.target
        module_name, _, attr_name = desc.target.partition(":")
        if not module_name or not attr_name:
            raise ConfigurationError(
                f"Invalid target specification {desc.target!r} for component {desc.id!r}."
            )
        try:
            module = importlib.import_module(module_name)
        except ImportError as exc:
            missing = exc.name or (
                desc.optional_dependencies[0] if desc.optional_dependencies else module_name
            )
            extra = _EXTRA_FOR_PACKAGE.get(
                missing,
                desc.optional_dependencies[0] if desc.optional_dependencies else "dev",
            )
            raise MissingDependencyError(missing, extra, feature=desc.id) from exc
        target = getattr(module, attr_name, None)
        if target is None or not callable(target):
            raise ConfigurationError(
                f"Target {desc.target!r} for component {desc.id!r} could not be resolved."
            )
        return target

    def resolve_config_class(self, desc: ComponentDescriptor) -> type[Any] | None:
        """Resolve the optional typed configuration dataclass for a descriptor."""
        if desc.config_class is None:
            return None
        if isinstance(desc.config_class, type):
            return desc.config_class
        module_name, _, attr_name = desc.config_class.partition(":")
        module = importlib.import_module(module_name)
        cls = getattr(module, attr_name)
        return cls

    def schema(
        self,
        identifier: str,
        *,
        category: str | None = None,
        allow_backend_introspection: bool = False,
    ) -> dict[str, Any]:
        """Return a machine-readable JSON Schema for the component's configuration.

        Operates strictly without importing heavy optional backends: checks
        ``desc.config_schema``, ``desc.config_class``, and the packaged
        authoritative ``builtin_schemas.json`` bundle before falling back to
        callable introspection when explicitly allowed or dependency-free.
        """
        desc = self.describe(identifier, category=category)
        if desc.config_schema is not None:
            return copy.deepcopy(desc.config_schema)
        builtin = _load_builtin_schemas().get(desc.id)
        if builtin is not None:
            return copy.deepcopy(builtin)
        config_cls = self.resolve_config_class(desc)
        if config_cls is not None and dataclasses.is_dataclass(config_cls):
            return schema_from_dataclass(config_cls)
        if allow_backend_introspection or not desc.optional_dependencies:
            target = self.resolve_target(desc.id)
            return schema_from_callable(target)
        props: dict[str, Any] = {}
        for cf in desc.component_fields:
            props[cf] = {
                "description": f"Nested component specification for '{cf}'.",
                "anyOf": [{"type": "object"}, {"type": "array"}, {"type": "null"}],
            }
        return {
            "type": "object",
            "title": desc.name,
            "description": desc.description,
            "properties": props,
            "additionalProperties": True,
            "x-lambdamodels-id": desc.id,
            "x-lambdamodels-backend": desc.backend.value,
            "x-lambdamodels-schema-source": "metadata",
        }

    def _effective_static_schema(self, desc: ComponentDescriptor) -> dict[str, Any] | None:
        if desc.config_schema is not None:
            return desc.config_schema
        return _load_builtin_schemas().get(desc.id)

    def validate(
        self,
        identifier_or_spec: str | Mapping[str, Any] | ComponentSpec,
        config: Mapping[str, Any] | ComponentSpec | None = None,
        *,
        category: str | None = None,
        check_signature: bool = False,
        _depth: int = 0,
    ) -> dict[str, Any]:
        """Validate configuration parameters statically without importing heavy backends.

        Accepts either ``catalog.validate(spec_dict)`` or ``catalog.validate("neural.mlp", params)``.
        Performs structural schema validation, dataclass validation (when available),
        and static semantic validation (bounds, divisibility, aliases, clustering
        compatibility, and recursive nested component specs).
        """
        identifier, params = _normalize_call_args(identifier_or_spec, config)
        desc = self.describe(identifier, category=category)

        # 1. Static schema structural + constraint validation (never imports torch/sklearn/POT)
        static_schema = self._effective_static_schema(desc)
        if static_schema is not None:
            _validate_against_static_schema(desc.id, static_schema, params)

        # 2. Static semantic validation (bounds, aliases, cross-field rules, recursion)
        validate_static_semantics(self, desc, params, _depth=_depth)

        config_cls = self.resolve_config_class(desc)
        if config_cls is not None:
            if hasattr(config_cls, "from_dict"):
                validated = config_cls.from_dict(params)
                return (
                    validated.to_dict()
                    if hasattr(validated, "to_dict")
                    else {"type": desc.id, **dict(params)}
                )
            try:
                config_cls(**params)
            except TypeError as exc:
                raise ConfigurationError(
                    f"Invalid configuration for {desc.id!r}: {exc}",
                    component=desc.id,
                ) from exc
            return {"type": desc.id, **dict(params)}

        if check_signature:
            target = self.resolve_target(desc.id)
            try:
                inspect.signature(target).bind(**params)
            except TypeError as exc:
                raise ConfigurationError(
                    f"Invalid parameters for {desc.id!r}: {exc}",
                    component=desc.id,
                ) from exc
        return {"type": desc.id, **copy.deepcopy(params)}

    def build(
        self,
        identifier_or_spec: str | Mapping[str, Any] | ComponentSpec,
        config: Mapping[str, Any] | ComponentSpec | None = None,
        *,
        category: str | None = None,
        _depth: int = 0,
        **kwargs: Any,
    ) -> Any:
        """Validate configuration, recursively build nested component fields, and construct the component."""
        identifier, params = _normalize_call_args(identifier_or_spec, config)
        if kwargs:
            params = {**params, **kwargs}
        desc = self.describe(identifier, category=category)

        # 1. Static validation before importing/allocating anything
        static_schema = self._effective_static_schema(desc)
        if static_schema is not None:
            _validate_against_static_schema(
                desc.id, static_schema, params, allow_live_objects=True
            )
        validate_static_semantics(self, desc, params, _depth=_depth)

        # Preserve canonical declarative config if JSON-serializable
        canonical_spec: dict[str, Any] | None = None
        try:
            canonical_spec = ComponentSpec(type=desc.id, params=params).to_dict()
        except ConfigurationError:
            canonical_spec = None

        # 2. Recursively resolve ONLY explicitly declared component_fields
        resolved_params = dict(params)
        for field_name in desc.component_fields:
            if field_name in resolved_params and resolved_params[field_name] is not None:
                resolved_params[field_name] = self._resolve_nested_field(
                    resolved_params[field_name], _depth=_depth + 1
                )

        target = self.resolve_target(desc.id)
        config_cls = self.resolve_config_class(desc)
        if config_cls is not None and hasattr(target, "from_config"):
            cfg = (
                config_cls.from_dict(resolved_params)
                if hasattr(config_cls, "from_dict")
                else config_cls(**resolved_params)
            )
            instance = target.from_config(cfg)
        else:
            try:
                instance = target(**resolved_params)
            except TypeError as exc:
                raise ConfigurationError(
                    f"Failed to construct {desc.id!r}: {exc}",
                    component=desc.id,
                ) from exc

        # Attach canonical declarative config and structural signature for stale-config detection
        if canonical_spec is not None and not hasattr(instance, "_lambdamodels_config"):
            try:
                instance._lambdamodels_config = canonical_spec
                if hasattr(instance, "_structural_signature"):
                    instance._lambdamodels_structural_signature = instance._structural_signature()
            except Exception:
                pass
        return instance

    def _resolve_nested_field(self, value: Any, *, _depth: int) -> Any:
        if isinstance(value, ComponentSpec):
            return self.build(value, _depth=_depth)
        if isinstance(value, Mapping):
            if "type" in value:
                return self.build(ComponentSpec.from_mapping(value), _depth=_depth)
            return {k: self._resolve_nested_field(v, _depth=_depth) for k, v in value.items()}
        if isinstance(value, list):
            return [self._resolve_nested_field(item, _depth=_depth) for item in value]
        if isinstance(value, tuple):
            return tuple(self._resolve_nested_field(item, _depth=_depth) for item in value)
        return value


def _normalize_call_args(
    identifier_or_spec: str | Mapping[str, Any] | ComponentSpec,
    config: Mapping[str, Any] | ComponentSpec | None,
) -> tuple[str, dict[str, Any]]:
    if isinstance(identifier_or_spec, ComponentSpec):
        if config is not None:
            raise ConfigurationError(
                "Pass either a ComponentSpec or (identifier, config), not both."
            )
        return identifier_or_spec.type, copy.deepcopy(identifier_or_spec.params)
    if isinstance(identifier_or_spec, Mapping):
        if config is not None:
            raise ConfigurationError(
                "Pass either a spec mapping or (identifier, config), not both."
            )
        spec = ComponentSpec.from_mapping(identifier_or_spec)
        return spec.type, copy.deepcopy(spec.params)
    return identifier_or_spec, _extract_params(config)


def _is_json_primitive_or_container(value: Any) -> bool:
    if value is None or isinstance(value, (bool, int, float, str)):
        return True
    if isinstance(value, Mapping):
        return all(
            isinstance(k, str) and _is_json_primitive_or_container(v) for k, v in value.items()
        )
    if isinstance(value, (list, tuple)):
        return all(_is_json_primitive_or_container(v) for v in value)
    return False


def _prepare_for_jsonschema(
    schema: Mapping[str, Any],
    params: Mapping[str, Any],
    *,
    allow_live_objects: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Prepare a JSON-Schema-compatible copy of ``params`` (converting tuples to lists).

    When ``allow_live_objects=True`` (used during ``catalog.build``), live Python
    objects (e.g. ``torch.nn.Module`` instances passed for ``encoder``/``head``/
    ``activation``) are temporarily omitted from JSON Schema type-checking ONLY
    when the field is a declared component/callable field, while all declarative
    JSON values (including ``None``, strings, booleans, dicts, lists, numbers)
    are strictly validated.
    """
    properties = schema.get("properties", {})
    cleaned_params: dict[str, Any] = {}
    live_fields: set[str] = set()

    def _convert(val: Any) -> Any:
        if isinstance(val, ComponentSpec):
            return val.to_dict()
        if dataclasses.is_dataclass(val) and not isinstance(val, type):
            if hasattr(val, "to_dict"):
                return val.to_dict()
            return dataclasses.asdict(val)
        if isinstance(val, tuple):
            return [_convert(v) for v in val]
        if isinstance(val, list):
            return [_convert(v) for v in val]
        if isinstance(val, Mapping):
            return {k: _convert(v) for k, v in val.items()}
        return val

    for key, val in params.items():
        if allow_live_objects and not _is_json_primitive_or_container(val):
            # Allow dataclass/ComponentSpec to be converted and validated strictly
            if isinstance(val, ComponentSpec) or (
                dataclasses.is_dataclass(val) and not isinstance(val, type)
            ):
                cleaned_params[key] = _convert(val)
                continue
            prop = properties.get(key, {})
            if prop.get("x-lambdamodels-component-field") or key in {
                "activation",
                "normalization",
                "distance",
                "pooling",
                "encoder",
                "head",
                "backbone",
                "layers",
                "heads",
                "encoders",
                "models",
                "steps",
                "transforms",
                "transform",
                "metric",
                "kernel",
                "similarity",
            }:
                live_fields.add(key)
                continue
        cleaned_params[key] = _convert(val)

    effective_schema = dict(schema)
    if live_fields and "required" in effective_schema:
        effective_schema["required"] = [
            req for req in effective_schema["required"] if req not in live_fields
        ]
    return effective_schema, cleaned_params


def _validate_against_static_schema(
    component_id: str,
    schema: Mapping[str, Any],
    params: Mapping[str, Any],
    *,
    allow_live_objects: bool = False,
) -> None:
    from jsonschema import Draft202012Validator

    effective_schema, prepared = _prepare_for_jsonschema(
        schema, params, allow_live_objects=allow_live_objects
    )
    validator = Draft202012Validator(effective_schema)
    errors = sorted(validator.iter_errors(prepared), key=lambda e: list(e.path))
    if not errors:
        return

    err = errors[0]
    field_path = ".".join(str(p) for p in err.path) if err.path else None
    if err.validator == "required":
        code = "MISSING_REQUIRED_PARAMETERS"
    elif err.validator == "additionalProperties":
        code = "UNKNOWN_PARAMETERS"
    elif err.validator == "enum":
        code = "INVALID_ENUM_VALUE"
    elif err.validator in {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"}:
        code = "OUT_OF_RANGE"
    elif err.validator in {"type", "anyOf", "oneOf"}:
        code = "INVALID_PARAMETER_TYPE"
    else:
        code = "SCHEMA_VALIDATION_ERROR"

    location = f"{component_id}.{field_path}" if field_path else component_id
    raise ConfigurationError(
        f"Configuration validation failed for {location}: {err.message}",
        code=code,
        component=component_id,
        field=field_path,
        validator=err.validator,
    )


def _extract_params(config: Mapping[str, Any] | ComponentSpec | None) -> dict[str, Any]:
    if config is None:
        return {}
    if isinstance(config, ComponentSpec):
        return copy.deepcopy(config.params)
    if dataclasses.is_dataclass(config) and not isinstance(config, type):
        if hasattr(config, "to_dict"):
            data = config.to_dict()
            return {k: v for k, v in data.items() if k != "type"}
        return dataclasses.asdict(config)
    if isinstance(config, Mapping):
        return {k: v for k, v in config.items() if k != "type"}
    raise ConfigurationError(f"Unsupported config object of type {type(config).__name__!r}.")


_DEFAULT_CATALOG: ComponentCatalog | None = None


def default_catalog() -> ComponentCatalog:
    """Return the process-wide default catalog populated with built-in descriptors."""
    global _DEFAULT_CATALOG
    if _DEFAULT_CATALOG is None:
        from lambdamodels.registry.builtins import register_builtins

        catalog = ComponentCatalog()
        register_builtins(catalog)
        _DEFAULT_CATALOG = catalog
    return _DEFAULT_CATALOG
