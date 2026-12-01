"""Metadata-only descriptors for LambdaModels components."""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from lambdamodels.core.capabilities import (
    BackendKind,
    CapabilityProfile,
    LearningMechanism,
    ModelFamily,
)


@dataclass(frozen=True)
class ScientificReference:
    """Scientific provenance or literature citation for an algorithm or architecture."""

    citation: str
    year: int | None = None
    url: str | None = None
    notes: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"citation": self.citation}
        if self.year is not None:
            out["year"] = self.year
        if self.url is not None:
            out["url"] = self.url
        if self.notes is not None:
            out["notes"] = self.notes
        return out


@dataclass(frozen=True)
class ComponentDescriptor:
    """Authoritative, lightweight metadata for a discoverable LambdaModels component.

    Descriptors never require importing heavy optional backends (PyTorch,
    scikit-learn, POT, etc.) to list, inspect, or obtain static schemas.

    ``implementation_status`` distinguishes:
    - ``"full"``: Complete implementation of the documented model/algorithm.
    - ``"adapter"``: Thin adapter around a mature native backend (e.g. scikit-learn).
    - ``"partial_core"``: Implements the neural/mathematical core without an external training loop.
    - ``"inspired"``: Inspired by a publication with documented deviations.
    - ``"experimental"``: Subject to API refinement.
    - ``"deprecated"``: Retained temporarily for migration.
    """

    id: str
    name: str
    description: str
    category: str
    family: ModelFamily
    backend: BackendKind
    learning_mechanism: LearningMechanism
    target: str | Callable[..., Any]
    optional_dependencies: tuple[str, ...] = ()
    capabilities: CapabilityProfile = field(default_factory=CapabilityProfile)
    aliases: tuple[str, ...] = ()
    config_class: str | type[Any] | None = None
    config_schema: dict[str, Any] | None = None
    component_fields: tuple[str, ...] = ()
    input_contract: str = ""
    output_contract: str = ""
    references: tuple[ScientificReference, ...] = ()
    version: str = "1.0.0"
    schema_version: str = "lambdamodels-component-v1"
    implementation_status: str = "full"
    known_limitations: str = ""
    serializable: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Serialize metadata to a JSON-compatible dictionary."""
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "category": self.category,
            "family": self.family.value,
            "backend": self.backend.value,
            "learning_mechanism": self.learning_mechanism.value,
            "target": (
                self.target
                if isinstance(self.target, str)
                else f"{self.target.__module__}:{self.target.__qualname__}"
            ),
            "optional_dependencies": list(self.optional_dependencies),
            "capabilities": self.capabilities.to_dict(),
            "aliases": list(self.aliases),
            "component_fields": list(self.component_fields),
            "input_contract": self.input_contract,
            "output_contract": self.output_contract,
            "references": [ref.to_dict() for ref in self.references],
            "version": self.version,
            "schema_version": self.schema_version,
            "implementation_status": self.implementation_status,
            "known_limitations": self.known_limitations,
            "serializable": self.serializable,
            "config_schema": copy.deepcopy(self.config_schema),
        }
