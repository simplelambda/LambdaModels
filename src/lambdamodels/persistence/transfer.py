"""Strict, validated partial learned-state transfer between compatible PyTorch models."""

from __future__ import annotations

import fnmatch
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Literal

from lambdamodels.core.errors import ContractError, MissingDependencyError


@dataclass(frozen=True)
class WeightTransferReport:
    """Structured report of a partial or full learned-state transfer."""

    requested_selectors: tuple[str, ...]
    matched_source: tuple[str, ...]
    transferred: tuple[str, ...]
    omitted: tuple[str, ...]
    missing: tuple[str, ...]
    incompatible: tuple[dict[str, Any], ...]
    remapped: dict[str, str]
    shared_aliases: tuple[str, ...]
    shared_conflicts: tuple[dict[str, Any], ...]
    unmatched_selectors: tuple[str, ...]
    modified: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _matches_pattern(name: str, pat: str) -> bool:
    return fnmatch.fnmatch(name, pat) or name == pat or name.startswith(f"{pat}.")


def _matches_any(name: str, patterns: Sequence[str]) -> bool:
    return any(_matches_pattern(name, pat) for pat in patterns)


def _apply_remap(key: str, remap: Mapping[str, str]) -> str:
    for src_prefix, dst_prefix in sorted(remap.items(), key=lambda kv: len(kv[0]), reverse=True):
        if key == src_prefix:
            return dst_prefix
        if key.startswith(src_prefix):
            return dst_prefix + key[len(src_prefix) :]
    return key


def transfer_weights(
    source: Any,
    target: Any,
    *,
    include: str | Sequence[str] | None = None,
    target_include: str | Sequence[str] | None = None,
    exclude: str | Sequence[str] | None = None,
    remap: Mapping[str, str] | None = None,
    strict_shapes: bool = True,
    strict_missing: bool = False,
    strict_selectors: bool = True,
    strict_shared: bool = True,
    allow_empty: bool = False,
    dtype_policy: Literal["cast", "strict"] = "cast",
    include_buffers: bool = True,
    dry_run: bool = False,
) -> WeightTransferReport:
    """Transfer learned parameters (and optionally buffers) from ``source`` to ``target``.

    Validates all selectors, key remappings, shapes, dtypes, and shared-storage
    consistency *before* mutating ``target`` so strict failures never leave
    ``target`` partially modified. Never mutates ``source``.
    """
    try:
        import torch
    except ImportError as exc:
        raise MissingDependencyError("torch", "neural", feature="transfer_weights") from exc

    if not isinstance(target, torch.nn.Module):
        raise TypeError("target must be a torch.nn.Module.")
    if dtype_policy not in {"cast", "strict"}:
        raise ValueError("dtype_policy must be 'cast' or 'strict'.")

    if isinstance(source, torch.nn.Module):
        src_state: dict[str, torch.Tensor] = dict(source.state_dict())
    elif isinstance(source, Mapping):
        src_state = dict(source)
    else:
        raise TypeError("source must be a torch.nn.Module or state_dict mapping.")

    include_pats = (
        [include] if isinstance(include, str) else (list(include) if include is not None else None)
    )
    target_include_pats = (
        [target_include]
        if isinstance(target_include, str)
        else (list(target_include) if target_include is not None else None)
    )
    exclude_pats = (
        [exclude] if isinstance(exclude, str) else (list(exclude) if exclude is not None else [])
    )
    remap_dict = dict(remap or {})

    # Validate include selector matches up front
    unmatched_selectors: list[str] = []
    if include_pats is not None:
        for pat in include_pats:
            if not any(_matches_pattern(k, pat) for k in src_state):
                unmatched_selectors.append(pat)

    # Collect target parameters and buffers
    target_entries: dict[str, torch.Tensor] = {}
    for name, param in target.named_parameters(remove_duplicate=False):
        target_entries[name] = param
    if include_buffers:
        for name, buf in target.named_buffers(remove_duplicate=False):
            if buf is not None:
                target_entries[name] = buf

    planned: list[tuple[str, str, torch.Tensor]] = []
    matched_source: list[str] = []
    omitted: list[str] = []
    incompatible: list[dict[str, Any]] = []
    remapped: dict[str, str] = {}
    matched_target_keys: dict[str, str] = {}  # dst_key -> first src_key
    ambiguous_remaps: list[dict[str, Any]] = []
    seen_target_ptrs: dict[int, tuple[str, str, torch.Tensor]] = {}
    shared_aliases: list[str] = []
    shared_conflicts: list[dict[str, Any]] = []

    for src_key, src_tensor in src_state.items():
        if include_pats is not None and not _matches_any(src_key, include_pats):
            omitted.append(src_key)
            continue
        if exclude_pats and _matches_any(src_key, exclude_pats):
            omitted.append(src_key)
            continue

        matched_source.append(src_key)
        dst_key = _apply_remap(src_key, remap_dict) if remap_dict else src_key
        if dst_key != src_key:
            remapped[src_key] = dst_key

        if dst_key not in target_entries:
            omitted.append(src_key)
            continue

        if dst_key in matched_target_keys:
            ambiguous_remaps.append(
                {
                    "target_key": dst_key,
                    "first_source_key": matched_target_keys[dst_key],
                    "conflicting_source_key": src_key,
                }
            )
            continue

        dst_tensor = target_entries[dst_key]
        if tuple(src_tensor.shape) != tuple(dst_tensor.shape):
            incompatible.append(
                {
                    "source_key": src_key,
                    "target_key": dst_key,
                    "reason": "shape_mismatch",
                    "source_shape": list(src_tensor.shape),
                    "target_shape": list(dst_tensor.shape),
                }
            )
            continue
        if dtype_policy == "strict" and src_tensor.dtype != dst_tensor.dtype:
            incompatible.append(
                {
                    "source_key": src_key,
                    "target_key": dst_key,
                    "reason": "dtype_mismatch",
                    "source_dtype": str(src_tensor.dtype),
                    "target_dtype": str(dst_tensor.dtype),
                }
            )
            continue

        matched_target_keys[dst_key] = src_key
        ptr = int(dst_tensor.data_ptr())
        if ptr in seen_target_ptrs and dst_tensor.numel() > 0:
            prev_src_key, prev_dst_key, prev_src_tensor = seen_target_ptrs[ptr]
            if not torch.equal(
                prev_src_tensor.detach().to(device=dst_tensor.device, dtype=dst_tensor.dtype),
                src_tensor.detach().to(device=dst_tensor.device, dtype=dst_tensor.dtype),
            ):
                shared_conflicts.append(
                    {
                        "first_source_key": prev_src_key,
                        "first_target_key": prev_dst_key,
                        "conflicting_source_key": src_key,
                        "conflicting_target_key": dst_key,
                        "reason": "conflicting_values_for_shared_storage",
                    }
                )
            else:
                shared_aliases.append(dst_key)
            continue

        seen_target_ptrs[ptr] = (src_key, dst_key, src_tensor)
        planned.append((src_key, dst_key, src_tensor))

    # Derive destination coverage scope: explicit target_include takes precedence;
    # otherwise remap source include/exclude patterns into destination namespace.
    if target_include_pats is not None:
        dst_include_pats: list[str] | None = target_include_pats
    elif include_pats is not None:
        dst_include_pats = [
            _apply_remap(pat, remap_dict) if remap_dict else pat for pat in include_pats
        ]
    else:
        dst_include_pats = None

    dst_exclude_pats = [
        _apply_remap(pat, remap_dict) if remap_dict else pat for pat in exclude_pats
    ]

    missing: list[str] = []
    for dst_key in target_entries:
        if dst_key in matched_target_keys:
            continue
        if dst_include_pats is not None and not _matches_any(dst_key, dst_include_pats):
            continue
        if dst_exclude_pats and _matches_any(dst_key, dst_exclude_pats):
            continue
        missing.append(dst_key)

    # Atomic strict validation BEFORE mutating target
    if strict_selectors and unmatched_selectors:
        raise ContractError(
            "WEIGHT_TRANSFER_UNMATCHED_SELECTOR",
            f"Include selector(s) matched no source entries: {unmatched_selectors}.",
            unmatched_selectors=unmatched_selectors,
        )
    if ambiguous_remaps:
        raise ContractError(
            "WEIGHT_TRANSFER_AMBIGUOUS_REMAP",
            f"Multiple source entries mapped to the same target key: {ambiguous_remaps}.",
            ambiguous_remaps=ambiguous_remaps,
        )
    if strict_shared and shared_conflicts:
        raise ContractError(
            "WEIGHT_TRANSFER_SHARED_CONFLICT",
            f"Conflicting source values mapped to shared target storage: {shared_conflicts}.",
            shared_conflicts=shared_conflicts,
        )
    if strict_shapes and incompatible:
        raise ContractError(
            "WEIGHT_TRANSFER_INCOMPATIBLE",
            f"Incompatible tensor shapes/dtypes during weight transfer: {incompatible}",
            incompatible=incompatible,
        )
    if strict_missing and missing:
        raise ContractError(
            "WEIGHT_TRANSFER_MISSING",
            f"Missing target keys during strict weight transfer: {missing}",
            missing=missing,
        )
    if not allow_empty and not planned:
        raise ContractError(
            "WEIGHT_TRANSFER_EMPTY",
            "Weight transfer matched zero transferable tensors; pass allow_empty=True if intentional.",
            requested_selectors=include_pats or [],
        )

    modified = False
    if not dry_run and planned:
        backups: list[tuple[torch.Tensor, torch.Tensor]] = []
        with torch.no_grad():
            try:
                for _, dst_key, src_tensor in planned:
                    dst_tensor = target_entries[dst_key]
                    backups.append((dst_tensor, dst_tensor.detach().clone()))
                    dst_tensor.copy_(
                        src_tensor.detach().to(device=dst_tensor.device, dtype=dst_tensor.dtype)
                    )
            except Exception:
                for dst_tensor, saved in reversed(backups):
                    dst_tensor.copy_(saved)
                raise
        modified = True

    return WeightTransferReport(
        requested_selectors=tuple(include_pats or ()),
        matched_source=tuple(matched_source),
        transferred=tuple(dst_key for _, dst_key, _ in planned),
        omitted=tuple(omitted),
        missing=tuple(missing),
        incompatible=tuple(incompatible),
        remapped=remapped,
        shared_aliases=tuple(shared_aliases),
        shared_conflicts=tuple(shared_conflicts),
        unmatched_selectors=tuple(unmatched_selectors),
        modified=modified,
    )
