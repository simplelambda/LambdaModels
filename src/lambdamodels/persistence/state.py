"""Safe persistence for classical estimators (skops) and JSON-stateful components."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from lambdamodels.core.immutable import atomic_json
from lambdamodels.models.classical.base import ClassicalEstimator
from lambdamodels.persistence.manifest import (
    ModelArtifactManifest,
    atomic_artifact_dir,
    make_manifest,
    safe_artifact_path,
)


def save_classical_model(
    estimator: ClassicalEstimator,
    directory: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Atomically save a fitted classical estimator with verified JSON config and skops state."""
    if not isinstance(estimator, ClassicalEstimator):
        raise TypeError("save_classical_model expects a ClassicalEstimator.")
    target_dir = Path(directory)
    config = estimator.get_config()
    prov = estimator.provenance()

    with atomic_artifact_dir(target_dir, overwrite=overwrite) as staging:
        atomic_json(staging / "config.json", config)
        state_file = "estimator.skops"
        estimator.save(staging / state_file, overwrite=True)
        manifest = make_manifest(
            artifact_kind="classical_estimator",
            backend=prov["backend"],
            backend_version=prov["backend_version"],
            component_id=config["type"],
            state_file=state_file,
            state_format="skops",
            artifact_dir=staging,
            tracked_files=["config.json", state_file],
            has_config=True,
            trust_policy="skops_explicit_trust",
        )
        manifest.write(staging / "manifest.json")
    return target_dir


def inspect_classical_artifact(directory: str | Path) -> list[str]:
    """Verify artifact integrity and return skops types requiring explicit trust approval."""
    target_dir = Path(directory)
    manifest = ModelArtifactManifest.read(target_dir / "manifest.json")
    manifest.verify_files(target_dir)
    return ClassicalEstimator.inspect_file(safe_artifact_path(target_dir, manifest.state_file))


def load_classical_model(
    directory: str | Path,
    *,
    estimator_cls: type[ClassicalEstimator] | None = None,
    trusted_types: list[str],
) -> ClassicalEstimator:
    """Verify SHA-256 integrity of all files and load a classical estimator after explicit trust approval."""
    from lambdamodels.models.classical.sklearn_estimators import SklearnEstimator

    target_dir = Path(directory)
    manifest = ModelArtifactManifest.read(target_dir / "manifest.json")
    manifest.verify_files(target_dir)
    state_path = safe_artifact_path(target_dir, manifest.state_file)
    cls = estimator_cls or SklearnEstimator
    return cls.load(state_path, trusted_types=trusted_types)


def save_stateful_component(
    component: Any,
    directory: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Atomically persist any JSON-stateful component (e.g. CategoricalFeatureEncoder, TrainStandardizer)."""
    if not hasattr(component, "state_dict"):
        raise TypeError(f"{type(component).__name__} does not expose state_dict().")
    target_dir = Path(directory)
    config = component.get_config() if hasattr(component, "get_config") else None

    with atomic_artifact_dir(target_dir, overwrite=overwrite) as staging:
        tracked: list[str] = []
        if config is not None:
            atomic_json(staging / "config.json", config)
            tracked.append("config.json")
        state_file = "state.json"
        atomic_json(staging / state_file, component.state_dict())
        tracked.append(state_file)
        manifest = make_manifest(
            artifact_kind="stateful_component",
            backend="numpy",
            backend_version=None,
            component_id=config.get("type") if isinstance(config, dict) else None,
            state_file=state_file,
            state_format="json_state",
            artifact_dir=staging,
            tracked_files=tracked,
            has_config=config is not None,
            trust_policy="json_state",
        )
        manifest.write(staging / "manifest.json")
    return target_dir


def load_stateful_component(
    directory: str | Path,
    component_cls: type[Any],
) -> Any:
    """Verify full artifact integrity and restore a JSON-stateful component."""
    target_dir = Path(directory)
    manifest = ModelArtifactManifest.read(target_dir / "manifest.json")
    manifest.verify_files(target_dir)
    state_path = safe_artifact_path(target_dir, manifest.state_file)
    state = json.loads(state_path.read_text(encoding="utf-8"))
    if hasattr(component_cls, "from_state_dict"):
        return component_cls.from_state_dict(state)
    instance = component_cls()
    instance.load_state_dict(state)
    return instance
