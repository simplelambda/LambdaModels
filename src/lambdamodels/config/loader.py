"""Declarative JSON and YAML configuration loading, dumping, validation, and construction."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from lambdamodels.config.schema import ComponentSpec
from lambdamodels.core.errors import ConfigurationError


def parse_config(source: str | Path | Mapping[str, Any] | ComponentSpec) -> ComponentSpec:
    """Parse a mapping, ComponentSpec, JSON/YAML string, or file path into a ComponentSpec."""
    if isinstance(source, ComponentSpec):
        return source
    if isinstance(source, Mapping):
        return ComponentSpec.from_mapping(source)
    if isinstance(source, Path):
        text = source.read_text(encoding="utf-8")
        return _parse_text(text, suffix=source.suffix.lower())
    if isinstance(source, str):
        candidate = Path(source)
        if (
            "\n" not in source
            and candidate.suffix.lower() in {".yaml", ".yml", ".json"}
            and candidate.exists()
        ):
            return _parse_text(
                candidate.read_text(encoding="utf-8"), suffix=candidate.suffix.lower()
            )
        return _parse_text(source, suffix="")
    raise ConfigurationError(f"Unsupported configuration source type: {type(source).__name__!r}.")


def _parse_text(text: str, *, suffix: str) -> ComponentSpec:
    if suffix == ".json":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ConfigurationError(f"Invalid JSON configuration: {exc}") from exc
    else:
        try:
            data = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise ConfigurationError(f"Invalid YAML configuration: {exc}") from exc
    if not isinstance(data, Mapping):
        raise ConfigurationError("Declarative configuration root must be a mapping.")
    return ComponentSpec.from_mapping(data)


def dump_config(
    spec: ComponentSpec | Mapping[str, Any],
    *,
    format: str = "yaml",
) -> str:
    """Serialize a ComponentSpec or mapping deterministically to JSON or YAML."""
    normalized = (
        spec.to_dict()
        if isinstance(spec, ComponentSpec)
        else ComponentSpec.from_mapping(spec).to_dict()
    )
    if format == "json":
        return json.dumps(normalized, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if format == "yaml":
        return yaml.safe_dump(normalized, sort_keys=True, default_flow_style=False)
    raise ConfigurationError(f"Unsupported dump format {format!r}; use 'yaml' or 'json'.")


def build_from_config(
    source: str | Path | Mapping[str, Any] | ComponentSpec,
) -> Any:
    """Validate a declarative configuration and construct the component via the default catalog."""
    from lambdamodels.registry.catalog import default_catalog

    spec = parse_config(source)
    return default_catalog().build(spec.type, spec.params)
