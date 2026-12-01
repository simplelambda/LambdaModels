"""Safe neural model persistence with full config+state integrity and shared-tensor support."""

from __future__ import annotations

import json
import random
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

import numpy as np

from lambdamodels.config.loader import build_from_config
from lambdamodels.core.errors import MissingDependencyError, PersistenceError
from lambdamodels.core.immutable import atomic_json
from lambdamodels.persistence.manifest import (
    ModelArtifactManifest,
    atomic_artifact_dir,
    make_manifest,
    safe_artifact_path,
)


@contextmanager
def _preserve_random_states(torch_mod: Any) -> Iterator[None]:
    """Preserve and restore Python, NumPy, PyTorch CPU, and (if initialized) CUDA RNG states.

    Avoids initializing CUDA when CUDA is not already initialized, and always
    restores all captured states even if the wrapped block raises.
    """
    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_cpu_state = torch_mod.random.get_rng_state()
    cuda_initialized = bool(
        hasattr(torch_mod, "cuda")
        and hasattr(torch_mod.cuda, "is_initialized")
        and torch_mod.cuda.is_initialized()
    )
    torch_cuda_states = torch_mod.cuda.get_rng_state_all() if cuda_initialized else None
    try:
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch_mod.random.set_rng_state(torch_cpu_state)
        if torch_cuda_states is not None:
            torch_mod.cuda.set_rng_state_all(torch_cuda_states)


def _extract_state_and_aliases(
    model: Any,
) -> tuple[dict[str, Any], dict[str, str], dict[str, str]]:
    """Extract CPU tensors, storage-aliased (tied/shared) tensors, and exact dtypes."""
    raw_state = model.state_dict()
    seen_storage: dict[tuple[int, tuple[int, ...], str, int], str] = {}
    unique_tensors: dict[str, Any] = {}
    aliases: dict[str, str] = {}
    tensor_dtypes: dict[str, str] = {}

    for key, tensor in raw_state.items():
        tensor_dtypes[key] = str(tensor.dtype)
        storage_key = (
            int(tensor.data_ptr()),
            tuple(tensor.shape),
            str(tensor.dtype),
            int(tensor.storage_offset()),
        )
        if storage_key in seen_storage and tensor.numel() > 0:
            aliases[key] = seen_storage[storage_key]
        else:
            seen_storage[storage_key] = key
            unique_tensors[key] = tensor.detach().cpu().contiguous()
    return unique_tensors, aliases, tensor_dtypes


def _resolve_torch_dtype(torch_mod: Any, dtype_str: str) -> Any:
    short = dtype_str.removeprefix("torch.")
    dtype = getattr(torch_mod, short, None)
    if not isinstance(dtype, torch_mod.dtype):
        raise PersistenceError("UNSUPPORTED_DTYPE", f"Unsupported tensor dtype {dtype_str!r}.")
    return dtype


def _restore_module_dtypes(
    model: Any,
    tensor_dtypes: Mapping[str, str],
    state_dict: Mapping[str, Any],
    torch_mod: Any,
) -> None:
    """Restore parameter and buffer dtypes on a reconstructed model while preserving shared Parameter objects."""
    seen_param_ids: set[int] = set()
    for name, param in model.named_parameters(remove_duplicate=False):
        if id(param) in seen_param_ids:
            continue
        seen_param_ids.add(id(param))
        target_dtype = None
        if name in tensor_dtypes:
            target_dtype = _resolve_torch_dtype(torch_mod, tensor_dtypes[name])
        elif name in state_dict:
            target_dtype = state_dict[name].dtype
        if target_dtype is not None and param.dtype != target_dtype:
            param.data = param.data.to(dtype=target_dtype)

    seen_buf_ids: set[int] = set()
    for name, buf in model.named_buffers(remove_duplicate=False):
        if buf is None or id(buf) in seen_buf_ids:
            continue
        seen_buf_ids.add(id(buf))
        target_dtype = None
        if name in tensor_dtypes:
            target_dtype = _resolve_torch_dtype(torch_mod, tensor_dtypes[name])
        elif name in state_dict:
            target_dtype = state_dict[name].dtype
        if target_dtype is not None and buf.dtype != target_dtype:
            buf.data = buf.data.to(dtype=target_dtype)


def _verify_module_dtypes(
    model: Any,
    tensor_dtypes: Mapping[str, str],
    state_dict: Mapping[str, Any],
    torch_mod: Any,
) -> None:
    """Verify every parameter and buffer in ``model`` matches the saved artifact dtypes before loading."""
    mismatches: list[dict[str, str]] = []
    for name, tensor in model.state_dict().items():
        expected_dtype = None
        if name in tensor_dtypes:
            expected_dtype = _resolve_torch_dtype(torch_mod, tensor_dtypes[name])
        elif name in state_dict:
            expected_dtype = state_dict[name].dtype
        if expected_dtype is not None and tensor.dtype != expected_dtype:
            mismatches.append(
                {
                    "key": name,
                    "artifact_dtype": str(expected_dtype),
                    "target_dtype": str(tensor.dtype),
                }
            )
    if mismatches:
        raise PersistenceError(
            "DTYPE_MISMATCH",
            f"Target model dtypes do not match saved artifact dtypes under dtype_policy='strict': "
            f"{mismatches[:5]}. Pass dtype_policy='restore' to restore saved precision or "
            "dtype_policy='cast' to deliberately convert into target dtypes.",
        )


def _verify_shared_storage(model: Any, shared_tensors: Mapping[str, str]) -> None:
    """Verify that every aliased tensor pair in the manifest shares storage on ``model``."""
    if not shared_tensors:
        return
    live_state = model.state_dict()
    for alias_key, canonical_key in shared_tensors.items():
        if alias_key not in live_state or canonical_key not in live_state:
            raise PersistenceError(
                "SHARED_PARAMETER_MISMATCH",
                f"Shared tensor pair ({alias_key!r}, {canonical_key!r}) missing from target model.",
            )
        t_alias = live_state[alias_key]
        t_canon = live_state[canonical_key]
        if t_alias.numel() > 0 and int(t_alias.data_ptr()) != int(t_canon.data_ptr()):
            raise PersistenceError(
                "SHARED_PARAMETER_MISMATCH",
                f"Model does not preserve shared parameter/tensor storage between "
                f"{alias_key!r} and {canonical_key!r}.",
            )


def save_neural_model(
    model: Any,
    directory: str | Path,
    *,
    config: Mapping[str, Any] | None = None,
    mode: str = "complete",
    weights_format: str = "auto",
    weights_only: bool | None = None,
    overwrite: bool = False,
) -> Path:
    """Atomically save a PyTorch model artifact into ``directory``.

    - ``mode="complete"`` (default): requires a valid, up-to-date declarative
      configuration (from ``config`` or ``model.get_config()``) and writes both
      ``config.json`` and weights with full SHA-256 + byte-size verification.
      Never silently downgrades to ``weights_only``.
    - ``mode="weights_only"`` (or ``weights_only=True``): omits ``config.json``
      and requires the caller to supply an instantiated ``model`` on load.
    - Handles shared/tied tensors cleanly under ``safetensors`` by deduplicating
      aliased storage and recording ``shared_tensors`` in the manifest.
    """
    try:
        import torch
    except ImportError as exc:
        raise MissingDependencyError("torch", "neural", feature="save_neural_model") from exc

    if not isinstance(model, torch.nn.Module):
        raise TypeError("save_neural_model expects a torch.nn.Module.")
    if weights_only is not None:
        mode = "weights_only" if weights_only else "complete"
    if mode not in {"complete", "weights_only"}:
        raise PersistenceError(
            "INVALID_MODE",
            f"mode must be 'complete' or 'weights_only', got {mode!r}.",
        )
    if weights_format not in {"auto", "safetensors", "torch_weights_only"}:
        raise PersistenceError(
            "INVALID_FORMAT",
            "weights_format must be 'auto', 'safetensors', or 'torch_weights_only'.",
        )

    resolved_config: dict[str, Any] | None = None
    if mode == "complete":
        if config is not None:
            resolved_config = dict(config)
        elif hasattr(model, "get_config"):
            try:
                resolved_config = model.get_config()
            except Exception as exc:
                raise PersistenceError(
                    "UNSERIALIZABLE_ARCHITECTURE",
                    f"Cannot save {type(model).__name__} in mode='complete': {exc}. "
                    "Pass an explicit `config` or save with `mode='weights_only'`.",
                ) from exc
        else:
            raise PersistenceError(
                "UNSERIALIZABLE_ARCHITECTURE",
                f"{type(model).__name__} does not expose get_config(); "
                "pass an explicit `config` or save with `mode='weights_only'`.",
            )

    use_safetensors = False
    st_torch: Any = None
    if weights_format in {"auto", "safetensors"}:
        try:
            import safetensors.torch as _st

            st_torch = _st
            use_safetensors = True
        except ImportError:
            if weights_format == "safetensors":
                raise MissingDependencyError(
                    "safetensors",
                    "persistence",
                    feature="save_neural_model(weights_format='safetensors')",
                ) from None

    from lambdamodels.models.utils import (
        ARCHITECTURE_FINGERPRINT_VERSION,
        architecture_fingerprint,
    )

    unique_tensors, aliases, tensor_dtypes = _extract_state_and_aliases(model)
    arch_fp = architecture_fingerprint(model)

    # Pre-publish verification: complete artifacts MUST reconstruct an architecturally
    # identical model (including module tree, non-parametric ops, shapes, and shared
    # parameters) BEFORE any files are published to disk, without mutating RNG state.
    if resolved_config is not None:
        with _preserve_random_states(torch):
            try:
                rebuilt = build_from_config(resolved_config)
            except Exception as exc:
                raise PersistenceError(
                    "UNSERIALIZABLE_ARCHITECTURE",
                    f"Configuration failed reconstructability verification before publishing: {exc}",
                ) from exc
            if not isinstance(rebuilt, torch.nn.Module):
                raise PersistenceError(
                    "UNSERIALIZABLE_ARCHITECTURE",
                    f"Configuration reconstructed {type(rebuilt).__name__}, expected torch.nn.Module.",
                )
            rebuilt_fp = architecture_fingerprint(rebuilt)
        if rebuilt_fp != arch_fp:
            raise PersistenceError(
                "ARCHITECTURE_MISMATCH",
                "Refusing to publish complete artifact: configuration reconstructs an "
                "architecture (module structure, operations, shapes, or shared parameters) "
                "that does not match the model being saved. Use `mode='weights_only'` if "
                "you only want to save weights.",
            )

    target_dir = Path(directory)

    with atomic_artifact_dir(target_dir, overwrite=overwrite) as staging:
        tracked: list[str] = []
        if resolved_config is not None:
            atomic_json(staging / "config.json", resolved_config)
            tracked.append("config.json")

        if use_safetensors:
            state_file = "weights.safetensors"
            st_torch.save_file(unique_tensors, str(staging / state_file))
            state_format = "safetensors"
            trust_policy = "safe_tensors"
        else:
            state_file = "weights.pt"
            torch.save(unique_tensors, staging / state_file)
            state_format = "torch_weights_only"
            trust_policy = "torch_weights_only"
        tracked.append(state_file)

        manifest = make_manifest(
            artifact_kind="complete_model" if resolved_config is not None else "weights_only",
            backend="pytorch",
            backend_version=torch.__version__,
            component_id=resolved_config.get("type") if resolved_config else None,
            state_file=state_file,
            state_format=state_format,
            artifact_dir=staging,
            tracked_files=tracked,
            has_config=resolved_config is not None,
            trust_policy=trust_policy,
            shared_tensors=aliases,
            architecture_fingerprint=arch_fp,
            architecture_fingerprint_version=ARCHITECTURE_FINGERPRINT_VERSION,
            tensor_dtypes=tensor_dtypes,
        )
        manifest.write(staging / "manifest.json")

    return target_dir


def load_neural_model(
    directory: str | Path,
    *,
    model: Any | None = None,
    map_location: str | Any = "cpu",
    strict: bool = True,
    dtype_policy: Literal["strict", "restore", "cast"] | None = None,
) -> Any:
    """Verify full artifact integrity, format/fingerprint compatibility, and restore a neural model.

    Randomness semantics: automatic model reconstruction preserves Python, NumPy,
    PyTorch CPU, and (when already initialized) CUDA RNG states.

    Numerical precision policies (``dtype_policy``):
    - When ``model is None`` (automatic reconstruction), defaults to ``"restore"``
      so saved dtypes (e.g. ``float64``, ``bfloat16``, mixed dtypes) are restored
      exactly while preserving shared ``nn.Parameter`` objects.
    - When ``model is not None``, defaults to ``"strict"``: raises
      ``PersistenceError("DTYPE_MISMATCH", ...)`` before mutating ``model`` if
      any parameter or buffer dtype differs from the saved artifact.
    - ``dtype_policy="restore"`` explicitly converts ``model`` parameter/buffer
      dtypes to match the saved artifact (preserving parameter sharing).
    - ``dtype_policy="cast"`` explicitly authorizes casting saved tensors into
      ``model``'s existing dtypes.
    """
    try:
        import torch
    except ImportError as exc:
        raise MissingDependencyError("torch", "neural", feature="load_neural_model") from exc

    if dtype_policy not in {None, "strict", "restore", "cast"}:
        raise PersistenceError(
            "INVALID_DTYPE_POLICY",
            f"dtype_policy must be 'strict', 'restore', 'cast', or None; got {dtype_policy!r}.",
        )

    target_dir = Path(directory)
    manifest = ModelArtifactManifest.read(target_dir / "manifest.json")
    if manifest.backend != "pytorch":
        raise PersistenceError(
            "BACKEND_MISMATCH",
            f"Expected pytorch artifact, got {manifest.backend!r}.",
        )
    # Verify ALL tracked files (including config.json and weights) BEFORE loading anything!
    manifest.verify_files(target_dir)

    from lambdamodels.models.utils import (
        ARCHITECTURE_FINGERPRINT_VERSION,
        architecture_fingerprint,
    )

    # Distinguish unsupported legacy format / fingerprint versions from architectural mismatches
    if strict and manifest.format_version == "lambdamodels-artifact-v1":
        raise PersistenceError(
            "UNSUPPORTED_LEGACY_FORMAT",
            "Artifact format 'lambdamodels-artifact-v1' lacks config integrity and "
            "versioned architectural fingerprints; cannot load under strict=True.",
        )
    if manifest.architecture_fingerprint is not None:
        if manifest.architecture_fingerprint_version != ARCHITECTURE_FINGERPRINT_VERSION:
            raise PersistenceError(
                "UNSUPPORTED_FINGERPRINT_VERSION",
                f"Artifact uses incompatible architecture fingerprint version "
                f"{manifest.architecture_fingerprint_version!r} (format {manifest.format_version!r}); "
                f"current version is {ARCHITECTURE_FINGERPRINT_VERSION!r}.",
            )

    model_was_reconstructed = model is None
    effective_dtype_policy = (
        dtype_policy if dtype_policy is not None else ("restore" if model_was_reconstructed else "strict")
    )

    if model is None:
        if not manifest.has_config or manifest.artifact_kind == "weights_only":
            raise PersistenceError(
                "WEIGHTS_ONLY_ARTIFACT",
                "This artifact is weights-only (no config.json); pass an instantiated `model` to load weights into.",
            )
        config_path = safe_artifact_path(target_dir, "config.json")
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        with _preserve_random_states(torch):
            model = build_from_config(cfg)

    if strict and manifest.architecture_fingerprint is not None:
        actual_fp = architecture_fingerprint(model)
        if actual_fp != manifest.architecture_fingerprint:
            raise PersistenceError(
                "ARCHITECTURE_MISMATCH",
                "Target model architecture does not match the saved architecture fingerprint. "
                "Use `transfer_weights(...)` for intentional cross-architecture weight transfer.",
            )

    state_path = safe_artifact_path(target_dir, manifest.state_file)
    if manifest.state_format == "safetensors":
        try:
            import safetensors.torch as st_torch
        except ImportError as exc:
            raise MissingDependencyError(
                "safetensors", "persistence", feature="load_neural_model"
            ) from exc
        state_dict = st_torch.load_file(str(state_path), device=str(map_location))
    elif manifest.state_format == "torch_weights_only":
        state_dict = torch.load(state_path, map_location=map_location, weights_only=True)
    else:
        raise PersistenceError(
            "UNSUPPORTED_FORMAT",
            f"Unsupported state format {manifest.state_format!r}.",
        )

    # Restore aliased/shared tensor entries recorded during deduplication
    for alias_key, canonical_key in manifest.shared_tensors.items():
        if canonical_key in state_dict and alias_key not in state_dict:
            state_dict[alias_key] = state_dict[canonical_key]

    if strict and manifest.shared_tensors:
        _verify_shared_storage(model, manifest.shared_tensors)

    # Enforce explicit numerical precision policy BEFORE mutating model weights
    if effective_dtype_policy == "strict":
        _verify_module_dtypes(model, manifest.tensor_dtypes, state_dict, torch)
    elif effective_dtype_policy == "restore":
        _restore_module_dtypes(model, manifest.tensor_dtypes, state_dict, torch)
    # effective_dtype_policy == "cast": explicitly authorized downcast/upcast via load_state_dict

    model.load_state_dict(state_dict, strict=strict)
    return model
