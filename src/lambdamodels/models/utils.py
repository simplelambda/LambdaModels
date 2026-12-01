"""Standalone inspection, state-management, and architectural fingerprinting utilities for any torch.nn.Module."""

from __future__ import annotations

import fnmatch
import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import nn

ARCHITECTURE_FINGERPRINT_VERSION = "arch-fp-v2"

_ARCHITECTURAL_ATTRS: tuple[str, ...] = (
    "residual",
    "bias",
    "dropout",
    "p",
    "eps",
    "negative_slope",
    "inplace",
    "num_heads",
    "heads",
    "pooling",
    "readout",
    "aggr",
    "normalize",
    "add_self_loops",
    "improved",
    "cached",
    "concat",
    "activation_name",
    "normalization_name",
    "kernel_size",
    "stride",
    "padding",
    "dilation",
    "groups",
    "affine",
    "elementwise_affine",
    "track_running_stats",
)


def _scalar_value(val: Any) -> Any:
    if val is None or isinstance(val, (bool, int, float, str)):
        return val
    if isinstance(val, (tuple, list)) and all(
        v is None or isinstance(v, (bool, int, float, str)) for v in val
    ):
        return list(val)
    return None


def architecture_fingerprint(module: nn.Module) -> str:
    """Compute a deterministic SHA-256 fingerprint of a PyTorch module's architecture.

    Captures the full module tree (qualified class names, ``extra_repr()``, and
    relevant scalar architectural attributes), parameter and buffer names and
    shapes, and parameter-sharing topology (tied parameter groups).

    Deliberately excludes numerical representation (parameter/buffer dtypes) and
    device placement so ``model.double()``, ``model.half()``, or ``model.to(device)``
    preserve architectural identity while structural or non-parametric mutations
    (such as replacing ``ReLU`` with ``Tanh``, changing ``Dropout(p=...)``, or
    tying/untying parameters) produce a distinct fingerprint.
    """
    if not isinstance(module, nn.Module):
        raise TypeError("architecture_fingerprint expects a torch.nn.Module.")

    modules_desc: list[dict[str, Any]] = []
    for name, sub in module.named_modules():
        cls = type(sub)
        attrs: dict[str, Any] = {}
        for attr in _ARCHITECTURAL_ATTRS:
            if attr in sub.__dict__:
                sv = _scalar_value(sub.__dict__[attr])
                if sv is not None:
                    attrs[attr] = sv
        modules_desc.append(
            {
                "name": name,
                "class": f"{cls.__module__}.{cls.__qualname__}",
                "extra_repr": sub.extra_repr(),
                "attrs": attrs,
            }
        )

    all_named_params = list(module.named_parameters(remove_duplicate=False))
    params_desc = [[name, list(param.shape)] for name, param in all_named_params]
    buffers_desc = [
        [name, list(buf.shape)]
        for name, buf in module.named_buffers(remove_duplicate=False)
        if buf is not None
    ]

    # Capture parameter-sharing topology (groups of parameter names referencing the same nn.Parameter)
    param_id_to_names: dict[int, list[str]] = {}
    for name, param in all_named_params:
        param_id_to_names.setdefault(id(param), []).append(name)
    shared_param_groups = sorted(
        sorted(names) for names in param_id_to_names.values() if len(names) > 1
    )

    payload = json.dumps(
        {
            "modules": modules_desc,
            "parameters": params_desc,
            "buffers": buffers_desc,
            "shared_parameters": shared_param_groups,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def predict_module(module: nn.Module, *args: Any, **kwargs: Any) -> Any:
    """Run inference on any ``torch.nn.Module`` under ``torch.inference_mode``.

    Invokes ``module(*args, **kwargs)`` so registered forward hooks execute, and
    restores every submodule's exact prior ``training`` flag even on exception.
    """
    if not isinstance(module, nn.Module):
        raise TypeError("predict_module expects a torch.nn.Module.")
    prior_modes = {sub: sub.training for sub in module.modules()}
    module.eval()
    try:
        with torch.inference_mode():
            return module(*args, **kwargs)
    finally:
        for sub, was_training in prior_modes.items():
            sub.train(was_training)


def count_parameters(
    module: nn.Module,
    trainable_only: bool = False,
    *,
    unique: bool = True,
) -> int:
    """Return total or trainable parameter count for any ``torch.nn.Module``."""
    if not isinstance(module, nn.Module):
        raise TypeError("count_parameters expects a torch.nn.Module.")
    params = module.parameters()
    if unique:
        seen: set[int] = set()
        total = 0
        for p in params:
            pid = id(p)
            if pid in seen:
                continue
            seen.add(pid)
            if not trainable_only or p.requires_grad:
                total += p.numel()
        return total
    if trainable_only:
        return sum(p.numel() for p in params if p.requires_grad)
    return sum(p.numel() for p in params)


def select_parameters(
    module: nn.Module,
    selector: str | Sequence[str] | None = None,
) -> list[tuple[str, nn.Parameter]]:
    """Resolve submodule names or glob patterns to matching ``(name, Parameter)`` pairs."""
    if not isinstance(module, nn.Module):
        raise TypeError("select_parameters expects a torch.nn.Module.")
    all_named = list(module.named_parameters(remove_duplicate=False))
    if selector is None:
        return all_named
    patterns = [selector] if isinstance(selector, str) else list(selector)
    if not patterns or any(not isinstance(p, str) or not p.strip() for p in patterns):
        raise ValueError("Parameter selector must be a non-empty string or sequence of strings.")

    modules = dict(module.named_modules())
    matched: list[tuple[str, nn.Parameter]] = []
    seen_names: set[str] = set()
    for pat in patterns:
        pat = pat.strip()
        found_for_pat = False
        if pat in modules:
            prefix = f"{pat}." if pat else ""
            for name, param in all_named:
                if not prefix or name.startswith(prefix):
                    found_for_pat = True
                    if name not in seen_names:
                        seen_names.add(name)
                        matched.append((name, param))
            if found_for_pat:
                continue
        for name, param in all_named:
            if fnmatch.fnmatch(name, pat) or any(
                fnmatch.fnmatch(mod_name, pat) and name.startswith(f"{mod_name}.")
                for mod_name in modules
                if mod_name
            ):
                found_for_pat = True
                if name not in seen_names:
                    seen_names.add(name)
                    matched.append((name, param))
        if not found_for_pat:
            raise ValueError(
                f"Selector {pat!r} did not match any submodule or parameter in "
                f"{type(module).__name__}."
            )
    return matched


def freeze_parameters(
    module: nn.Module,
    selector: str | Sequence[str] | None = None,
) -> list[str]:
    """Disable gradients for all or selected parameters on any ``torch.nn.Module``."""
    selected = select_parameters(module, selector)
    for _, param in selected:
        param.requires_grad = False
    return [name for name, _ in selected]


def unfreeze_parameters(
    module: nn.Module,
    selector: str | Sequence[str] | None = None,
) -> list[str]:
    """Enable gradients for all or selected parameters on any ``torch.nn.Module``."""
    selected = select_parameters(module, selector)
    for _, param in selected:
        param.requires_grad = True
    return [name for name, _ in selected]


def parameter_summary(module: nn.Module) -> dict[str, Any]:
    """Inspect total, trainable, frozen, and shared parameter counts for any ``torch.nn.Module``."""
    if not isinstance(module, nn.Module):
        raise TypeError("parameter_summary expects a torch.nn.Module.")
    all_named = list(module.named_parameters(remove_duplicate=False))
    unique_ids: dict[int, list[str]] = {}
    for name, param in all_named:
        unique_ids.setdefault(id(param), []).append(name)
    shared_groups = [tuple(names) for names in unique_ids.values() if len(names) > 1]
    trainable = count_parameters(module, trainable_only=True, unique=True)
    total = count_parameters(module, trainable_only=False, unique=True)
    return {
        "total": total,
        "trainable": trainable,
        "frozen": total - trainable,
        "shared_parameter_groups": shared_groups,
    }


def select_parameter_groups(
    module: nn.Module,
    groups: Mapping[str, str | Sequence[str]] | None = None,
    *,
    include_unmatched_as: str | None = "default",
) -> dict[str, tuple[nn.Parameter, ...]]:
    """Build non-overlapping named parameter groups for any ``torch.nn.Module``."""
    if not isinstance(module, nn.Module):
        raise TypeError("select_parameter_groups expects a torch.nn.Module.")
    if groups is None:
        return {"default": tuple(module.parameters())}

    assigned_ids: dict[int, str] = {}
    result: dict[str, tuple[nn.Parameter, ...]] = {}
    for group_name, selector in groups.items():
        matched = select_parameters(module, selector)
        group_params: list[nn.Parameter] = []
        seen_in_group: set[int] = set()
        for pname, param in matched:
            pid = id(param)
            if pid in assigned_ids:
                raise ValueError(
                    f"Parameter {pname!r} overlaps between groups "
                    f"{assigned_ids[pid]!r} and {group_name!r}."
                )
            if pid not in seen_in_group:
                seen_in_group.add(pid)
                group_params.append(param)
        for p in group_params:
            assigned_ids[id(p)] = group_name
        result[group_name] = tuple(group_params)

    if include_unmatched_as is not None:
        leftover = tuple(p for p in module.parameters() if id(p) not in assigned_ids)
        if leftover:
            if include_unmatched_as in result:
                raise ValueError(
                    f"Unmatched parameter fallback group {include_unmatched_as!r} already exists."
                )
            result[include_unmatched_as] = leftover
    return result


__all__ = [
    "ARCHITECTURE_FINGERPRINT_VERSION",
    "architecture_fingerprint",
    "count_parameters",
    "freeze_parameters",
    "parameter_summary",
    "predict_module",
    "select_parameter_groups",
    "select_parameters",
    "unfreeze_parameters",
]
