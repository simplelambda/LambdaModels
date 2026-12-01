"""Artifact manifest, SHA-256/size verification, path safety, and atomic directory publication."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

from lambdamodels._version import VERSION
from lambdamodels.core.errors import PersistenceError
from lambdamodels.core.immutable import atomic_json

ARTIFACT_FORMAT_VERSION = "lambdamodels-artifact-v3"
SUPPORTED_FORMAT_VERSIONS = frozenset(
    {"lambdamodels-artifact-v1", "lambdamodels-artifact-v2", ARTIFACT_FORMAT_VERSION}
)


def file_sha256(path: Path) -> str:
    """Compute hex SHA-256 digest of a file in bounded 1 MiB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_artifact_path(root: Path, rel_path: str) -> Path:
    """Resolve ``rel_path`` under ``root`` and reject traversal, absolute paths, or escaping symlinks."""
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise PersistenceError(
            "INVALID_PATH", "Artifact file reference must be a non-empty string."
        )
    candidate = Path(rel_path)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise PersistenceError(
            "PATH_TRAVERSAL",
            f"Artifact file path {rel_path!r} escapes artifact directory.",
        )
    resolved_root = root.resolve()
    resolved_target = (resolved_root / candidate).resolve()
    try:
        resolved_target.relative_to(resolved_root)
    except ValueError as exc:
        raise PersistenceError(
            "PATH_TRAVERSAL",
            f"Artifact file path {rel_path!r} resolves outside {resolved_root}.",
        ) from exc
    return resolved_target


@contextmanager
def atomic_artifact_dir(destination: Path, *, overwrite: bool) -> Iterator[Path]:
    """Stage artifact files in a sibling temp directory and publish atomically on success."""
    dest = Path(destination)
    if dest.exists() and any(dest.iterdir()) and not overwrite:
        raise FileExistsError(f"Artifact already exists at {dest}; pass overwrite=True.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    staging = dest.parent / f".{dest.name}.{os.getpid()}.{uuid4().hex}.staging"
    staging.mkdir(parents=True, exist_ok=False)
    try:
        yield staging
        if dest.exists():
            if any(dest.iterdir()) and not overwrite:
                raise FileExistsError(f"Artifact already exists at {dest}; pass overwrite=True.")
            backup = dest.parent / f".{dest.name}.{os.getpid()}.{uuid4().hex}.old"
            os.replace(dest, backup)
            try:
                os.replace(staging, dest)
            except Exception:
                os.replace(backup, dest)
                raise
            finally:
                if backup.exists():
                    shutil.rmtree(backup, ignore_errors=True)
        else:
            os.replace(staging, dest)
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)


@dataclass(frozen=True)
class ModelArtifactManifest:
    """Self-describing manifest covering ALL files in a saved model artifact.

    Note: SHA-256 digests detect accidental corruption and inconsistent edits
    between configuration and weights; they do not establish cryptographic
    authenticity for artifacts from untrusted third parties.
    """

    format_version: str
    artifact_kind: str
    lambdamodels_version: str
    backend: str
    backend_version: str | None
    component_id: str | None
    state_file: str
    state_format: str
    state_sha256: str
    has_config: bool
    trust_policy: str
    files: dict[str, dict[str, Any]] = field(default_factory=dict)
    shared_tensors: dict[str, str] = field(default_factory=dict)
    architecture_fingerprint: str | None = None
    architecture_fingerprint_version: str | None = None
    tensor_dtypes: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def write(self, path: Path) -> Path:
        return atomic_json(path, self.to_dict())

    def verify_files(self, root: Path) -> None:
        """Verify path safety, existence, size, and SHA-256 for every declared artifact file."""
        # Always verify state_file even for legacy v1 manifests
        state_path = safe_artifact_path(root, self.state_file)
        if not state_path.exists():
            raise PersistenceError("MISSING_STATE", f"State file not found at {state_path}.")
        if file_sha256(state_path) != self.state_sha256:
            raise PersistenceError(
                "CHECKSUM_MISMATCH",
                f"State file {self.state_file!r} SHA-256 digest does not match manifest.",
            )

        if self.has_config and self.format_version in {
            "lambdamodels-artifact-v2",
            ARTIFACT_FORMAT_VERSION,
        }:
            if "config.json" not in self.files:
                raise PersistenceError(
                    "INVALID_MANIFEST",
                    "Manifest declares has_config=True but omits 'config.json' integrity entry.",
                )

        for rel_name, meta in self.files.items():
            target = safe_artifact_path(root, rel_name)
            if not target.exists():
                raise PersistenceError(
                    "MISSING_FILE",
                    f"Declared artifact file {rel_name!r} is missing.",
                )
            if not isinstance(meta, dict) or "sha256" not in meta or "size_bytes" not in meta:
                raise PersistenceError(
                    "INVALID_MANIFEST",
                    f"Malformed integrity metadata for {rel_name!r}.",
                )
            actual_size = target.stat().st_size
            if actual_size != meta["size_bytes"]:
                raise PersistenceError(
                    "SIZE_MISMATCH",
                    f"Artifact file {rel_name!r} size ({actual_size}) differs from manifest ({meta['size_bytes']}).",
                )
            if file_sha256(target) != meta["sha256"]:
                raise PersistenceError(
                    "CHECKSUM_MISMATCH",
                    f"Artifact file {rel_name!r} SHA-256 digest does not match manifest.",
                )

    @classmethod
    def read(cls, path: Path) -> ModelArtifactManifest:
        if not path.exists():
            raise PersistenceError("MISSING_MANIFEST", f"Artifact manifest not found at {path}.")
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise PersistenceError("CORRUPT_MANIFEST", f"Failed to parse manifest: {exc}") from exc
        if not isinstance(raw, dict):
            raise PersistenceError("INVALID_MANIFEST", "Manifest root must be a JSON object.")
        version = raw.get("format_version")
        if version not in SUPPORTED_FORMAT_VERSIONS:
            raise PersistenceError(
                "UNSUPPORTED_FORMAT",
                f"Unsupported artifact format_version: {version!r}.",
            )
        if version == "lambdamodels-artifact-v1":
            raw = {
                "artifact_kind": "complete_model" if raw.get("has_config") else "weights_only",
                "files": {},
                "shared_tensors": {},
                **raw,
            }
        try:
            return cls(**raw)
        except TypeError as exc:
            raise PersistenceError("INVALID_MANIFEST", f"Malformed manifest fields: {exc}") from exc


def make_manifest(
    *,
    artifact_kind: str,
    backend: str,
    backend_version: str | None,
    component_id: str | None,
    state_file: str,
    state_format: str,
    artifact_dir: Path,
    tracked_files: list[str],
    has_config: bool,
    trust_policy: str,
    shared_tensors: dict[str, str] | None = None,
    architecture_fingerprint: str | None = None,
    architecture_fingerprint_version: str | None = None,
    tensor_dtypes: dict[str, str] | None = None,
) -> ModelArtifactManifest:
    file_entries: dict[str, dict[str, Any]] = {}
    for rel in sorted(set(tracked_files)):
        target = safe_artifact_path(artifact_dir, rel)
        file_entries[rel] = {
            "sha256": file_sha256(target),
            "size_bytes": target.stat().st_size,
        }
    return ModelArtifactManifest(
        format_version=ARTIFACT_FORMAT_VERSION,
        artifact_kind=artifact_kind,
        lambdamodels_version=VERSION,
        backend=backend,
        backend_version=backend_version,
        component_id=component_id,
        state_file=state_file,
        state_format=state_format,
        state_sha256=file_entries[state_file]["sha256"],
        has_config=has_config,
        trust_policy=trust_policy,
        files=file_entries,
        shared_tensors=dict(shared_tensors or {}),
        architecture_fingerprint=architecture_fingerprint,
        architecture_fingerprint_version=architecture_fingerprint_version,
        tensor_dtypes=dict(tensor_dtypes or {}),
    )
