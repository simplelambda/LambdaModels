"""Explicit configuration codecs for custom Python objects (no eval or arbitrary imports)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from lambdamodels.core.errors import ConfigurationError


@dataclass(frozen=True)
class ConfigCodec:
    """Explicit encoder/decoder pair for a custom Python type."""

    tag: str
    python_type: type[Any]
    encode: Callable[[Any], dict[str, Any]]
    decode: Callable[[dict[str, Any]], Any]


class CodecRegistry:
    """Registry of explicit codecs; refuses unregistered tags or dynamic imports."""

    def __init__(self) -> None:
        self._by_tag: dict[str, ConfigCodec] = {}
        self._by_type: dict[type[Any], ConfigCodec] = {}

    def register(self, codec: ConfigCodec, *, replace: bool = False) -> None:
        """Register an explicit codec under its stable tag."""
        if not codec.tag or not isinstance(codec.tag, str):
            raise ConfigurationError("Codec tag must be a non-empty string.")
        if codec.tag in self._by_tag and not replace:
            raise ConfigurationError(
                f"Codec tag {codec.tag!r} is already registered; pass replace=True explicitly."
            )
        self._by_tag[codec.tag] = codec
        self._by_type[codec.python_type] = codec

    def encode(self, value: Any) -> dict[str, Any]:
        """Encode a registered custom object into a tagged JSON-safe mapping."""
        codec = self._by_type.get(type(value))
        if codec is None:
            raise ConfigurationError(
                f"No configuration codec registered for type {type(value).__name__!r}. "
                "Register a ConfigCodec explicitly before serializing custom objects."
            )
        payload = codec.encode(value)
        if not isinstance(payload, dict):
            raise ConfigurationError(f"Codec {codec.tag!r} encode() must return a dict.")
        return {"$codec": codec.tag, "data": payload}

    def decode(self, mapping: dict[str, Any]) -> Any:
        """Decode a tagged mapping using a previously registered codec."""
        tag = mapping.get("$codec")
        if not isinstance(tag, str) or tag not in self._by_tag:
            raise ConfigurationError(
                f"Unknown or unregistered codec tag {tag!r}.",
                code="UNKNOWN_CODEC",
            )
        data = mapping.get("data")
        if not isinstance(data, dict):
            raise ConfigurationError(f"Codec payload for {tag!r} must be a mapping.")
        return self._by_tag[tag].decode(data)

    def tags(self) -> tuple[str, ...]:
        """Return all registered codec tags in sorted order."""
        return tuple(sorted(self._by_tag))


DEFAULT_CODECS = CodecRegistry()
