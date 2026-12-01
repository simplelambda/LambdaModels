"""Composable preprocessing pipeline with strict fit/transform separation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from lambdamodels.core.errors import ConfigurationError, ContractError


class PreprocessingPipeline:
    """Sequential composition of preprocessing transformers.

    ``fit`` fits each step strictly on training data and transforms sequentially
    into the next step. ``transform`` never refits or mutates learned state.
    """

    def __init__(self, steps: Sequence[tuple[str, Any]]) -> None:
        if not steps:
            raise ConfigurationError("PreprocessingPipeline requires at least one step.")
        seen: set[str] = set()
        normalized: list[tuple[str, Any]] = []
        for name, transformer in steps:
            if not isinstance(name, str) or not name.strip():
                raise ConfigurationError("Each pipeline step name must be a non-empty string.")
            if name in seen:
                raise ConfigurationError(f"Duplicate pipeline step name {name!r}.")
            if not (hasattr(transformer, "fit") and hasattr(transformer, "transform")):
                raise TypeError(f"Step {name!r} must implement fit() and transform().")
            seen.add(name)
            normalized.append((name, transformer))
        self.steps: tuple[tuple[str, Any], ...] = tuple(normalized)
        self._fitted = False

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    @property
    def named_steps(self) -> dict[str, Any]:
        return dict(self.steps)

    def fit(self, X: Any, y: Any = None) -> PreprocessingPipeline:
        current = X
        for _, step in self.steps:
            step.fit(current, y)
            current = step.transform(current)
        self._fitted = True
        return self

    def transform(self, X: Any) -> Any:
        if not self._fitted:
            raise ContractError("UNFITTED_STATE", "PreprocessingPipeline must be fitted first.")
        current = X
        for _, step in self.steps:
            current = step.transform(current)
        return current

    def fit_transform(self, X: Any, y: Any = None) -> Any:
        current = X
        for _, step in self.steps:
            step.fit(current, y)
            current = step.transform(current)
        self._fitted = True
        return current

    def get_config(self) -> dict[str, Any]:
        return {
            "steps": [{"name": name, "component": step.get_config()} for name, step in self.steps]
        }

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> PreprocessingPipeline:
        from lambdamodels.config.loader import build_from_config

        raw_steps = config.get("steps")
        if not isinstance(raw_steps, Sequence) or not raw_steps:
            raise ConfigurationError(
                "PreprocessingPipeline config requires a non-empty 'steps' list."
            )
        built: list[tuple[str, Any]] = []
        for item in raw_steps:
            if not isinstance(item, Mapping) or "name" not in item or "component" not in item:
                raise ConfigurationError("Each pipeline step requires 'name' and 'component'.")
            built.append((str(item["name"]), build_from_config(item["component"])))
        return cls(built)
