"""Native PyTorch base class for LambdaModels neural architectures."""

from __future__ import annotations

import fnmatch
import functools
import inspect
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import nn

from lambdamodels.core.capabilities import CapabilityProfile, EffectiveCapabilities

_CLASS_TARGET_TO_ID_CACHE: dict[str, str | None] = {}


def _lookup_catalog_id_for_class(cls: type[Any]) -> str | None:
    target_key = f"{cls.__module__}:{cls.__qualname__}"
    if target_key in _CLASS_TARGET_TO_ID_CACHE:
        return _CLASS_TARGET_TO_ID_CACHE[target_key]
    try:
        from lambdamodels.registry.catalog import default_catalog

        cat = default_catalog()
        for desc in cat.list():
            if desc.target == target_key:
                _CLASS_TARGET_TO_ID_CACHE[target_key] = desc.id
                return desc.id
    except Exception:
        return None
    _CLASS_TARGET_TO_ID_CACHE[target_key] = None
    return None


def _normalize_direct_init_value(val: Any) -> Any:
    """Convert registered component classes or Configurable instances to canonical declarative values."""
    if isinstance(val, type):
        comp_id = _lookup_catalog_id_for_class(val)
        if comp_id is not None:
            return comp_id
        return val
    if hasattr(val, "get_config") and callable(val.get_config):
        try:
            return val.get_config()
        except Exception:
            return val
    if isinstance(val, tuple):
        return [_normalize_direct_init_value(v) for v in val]
    if isinstance(val, list):
        return [_normalize_direct_init_value(v) for v in val]
    if isinstance(val, Mapping):
        return {k: _normalize_direct_init_value(v) for k, v in val.items()}
    return val


class NeuralModel(nn.Module, ABC):
    """Base class for native PyTorch neural network architectures in LambdaModels.

    Preserves native ``torch.nn.Module`` semantics (``forward``, autograd,
    hooks, ``state_dict``, ``load_state_dict``, ``to(device, dtype)``, standard
    PyTorch optimizers) without imposing a custom trainer or tensor wrapper.
    """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        orig_init = cls.__dict__.get("__init__")
        if orig_init is None or getattr(orig_init, "_lambdamodels_wrapped", False):
            return

        @functools.wraps(orig_init)
        def _wrapped_init(self: Any, *args: Any, **init_kwargs: Any) -> None:
            is_top_level = type(self) is cls
            captured_params: dict[str, Any] | None = None
            if is_top_level:
                try:
                    sig = inspect.signature(orig_init)
                    bound = sig.bind(self, *args, **init_kwargs)
                    bound.apply_defaults()
                    captured_params = {
                        k: _normalize_direct_init_value(v)
                        for k, v in bound.arguments.items()
                        if k != "self"
                    }
                except Exception:
                    captured_params = None

            orig_init(self, *args, **init_kwargs)

            if is_top_level and not hasattr(self, "_lambdamodels_config") and captured_params is not None:
                comp_id = _lookup_catalog_id_for_class(cls)
                if comp_id is not None:
                    try:
                        from lambdamodels.config.schema import ComponentSpec

                        spec = ComponentSpec(type=comp_id, params=captured_params).to_dict()
                        self._lambdamodels_config = spec
                        self._lambdamodels_structural_signature = self._structural_signature()
                    except Exception:
                        pass

        _wrapped_init._lambdamodels_wrapped = True  # type: ignore[attr-defined]
        cls.__init__ = _wrapped_init  # type: ignore[method-assign]

    output_schema: dict[str, Any] = {}
    capabilities: CapabilityProfile = CapabilityProfile(
        differentiable=True,
        supports_forward=True,
        supports_predict=True,
        supports_gpu=True,
        stateful=True,
    )

    @abstractmethod
    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """Compute model outputs for the supplied inputs."""
        raise NotImplementedError

    def predict(self, *args: Any, **kwargs: Any) -> Any:
        """Run inference under ``torch.inference_mode`` preserving every submodule's train/eval mode.

        Invokes ``self(*args, **kwargs)`` rather than ``self.forward(...)`` so
        registered forward hooks and pre-hooks execute normally, and restores
        each submodule's exact prior ``training`` flag even if inference raises.
        """
        prior_modes = {module: module.training for module in self.modules()}
        self.eval()
        try:
            with torch.inference_mode():
                return self(*args, **kwargs)
        finally:
            for module, was_training in prior_modes.items():
                module.train(was_training)

    def num_parameters(self, trainable_only: bool = False, *, unique: bool = True) -> int:
        """Return total or trainable parameter count (deduplicating tied parameters by default)."""
        params = self.parameters()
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

    def _select_parameters(
        self, selector: str | Sequence[str] | None
    ) -> list[tuple[str, nn.Parameter]]:
        """Resolve submodule names or glob patterns to matching ``(name, Parameter)`` pairs."""
        all_named = list(self.named_parameters(remove_duplicate=False))
        if selector is None:
            return all_named
        patterns = [selector] if isinstance(selector, str) else list(selector)
        if not patterns or any(not isinstance(p, str) or not p.strip() for p in patterns):
            raise ValueError(
                "Parameter selector must be a non-empty string or sequence of strings."
            )

        modules = dict(self.named_modules())
        matched: list[tuple[str, nn.Parameter]] = []
        seen_names: set[str] = set()
        for pat in patterns:
            pat = pat.strip()
            found_for_pat = False
            # 1. Exact submodule match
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
            # 2. Exact parameter name or glob pattern against parameter / submodule names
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
                    f"{type(self).__name__}."
                )
        return matched

    def freeze(self, selector: str | Sequence[str] | None = None) -> list[str]:
        """Disable gradients for all or selected parameters without altering train/eval modes.

        Returns the list of parameter names whose ``requires_grad`` was set to ``False``.
        """
        selected = self._select_parameters(selector)
        for _, param in selected:
            param.requires_grad = False
        return [name for name, _ in selected]

    def unfreeze(self, selector: str | Sequence[str] | None = None) -> list[str]:
        """Enable gradients for all or selected parameters without altering train/eval modes.

        Returns the list of parameter names whose ``requires_grad`` was set to ``True``.
        """
        selected = self._select_parameters(selector)
        for _, param in selected:
            param.requires_grad = True
        return [name for name, _ in selected]

    def trainable_parameters(self) -> tuple[nn.Parameter, ...]:
        """Return unique parameters with ``requires_grad=True``."""
        return tuple(p for p in self.parameters() if p.requires_grad)

    def frozen_parameters(self) -> tuple[nn.Parameter, ...]:
        """Return unique parameters with ``requires_grad=False``."""
        return tuple(p for p in self.parameters() if not p.requires_grad)

    def parameter_summary(self) -> dict[str, Any]:
        """Inspect total, trainable, frozen, and shared parameter counts."""
        all_named = list(self.named_parameters(remove_duplicate=False))
        unique_ids: dict[int, list[str]] = {}
        for name, param in all_named:
            unique_ids.setdefault(id(param), []).append(name)
        shared_groups = [tuple(names) for names in unique_ids.values() if len(names) > 1]
        trainable = self.num_parameters(trainable_only=True, unique=True)
        total = self.num_parameters(trainable_only=False, unique=True)
        return {
            "total": total,
            "trainable": trainable,
            "frozen": total - trainable,
            "shared_parameter_groups": shared_groups,
        }

    def parameter_groups(
        self,
        groups: Mapping[str, str | Sequence[str]] | None = None,
        *,
        include_unmatched_as: str | None = "default",
    ) -> dict[str, tuple[nn.Parameter, ...]]:
        """Return named parameter groups for optimizer-specific overrides.

        When ``groups`` is provided (mapping group name -> selector(s)),
        overlapping parameter assignments (including via shared/tied parameters)
        raise ``ValueError``.
        """
        if groups is None:
            return {"default": tuple(self.parameters())}

        assigned_ids: dict[int, str] = {}
        result: dict[str, tuple[nn.Parameter, ...]] = {}
        for group_name, selector in groups.items():
            matched = self._select_parameters(selector)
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
            leftover = tuple(p for p in self.parameters() if id(p) not in assigned_ids)
            if leftover:
                if include_unmatched_as in result:
                    raise ValueError(
                        f"Unmatched parameter fallback group {include_unmatched_as!r} already exists."
                    )
                result[include_unmatched_as] = leftover
        return result

    def _structural_signature(self) -> str:
        from lambdamodels.models.utils import architecture_fingerprint

        return architecture_fingerprint(self)

    def get_config(self) -> dict[str, Any]:
        """Return canonical JSON/YAML-serializable configuration when available.

        Rejects stale cached configurations if the model's parameter structure
        was mutated after construction (e.g. by replacing a submodule).
        """
        import copy

        from lambdamodels.core.errors import ConfigurationError

        cfg = getattr(self, "_lambdamodels_config", None)
        if cfg is None:
            raise ConfigurationError(
                f"{type(self).__name__} was not constructed from a declarative configuration; "
                "pass an explicit `config` or save with `mode='weights_only'`."
            )
        recorded_sig = getattr(self, "_lambdamodels_structural_signature", None)
        if recorded_sig is not None and self._structural_signature() != recorded_sig:
            raise ConfigurationError(
                f"Cached configuration on {type(self).__name__} is stale because the model "
                "structure was modified after construction.",
                code="STALE_CONFIGURATION",
            )
        return copy.deepcopy(cfg)

    def effective_capabilities(self) -> EffectiveCapabilities:
        """Return runtime capabilities reflecting current device and trainable state."""
        params = list(self.parameters())
        has_trainable = any(p.requires_grad for p in params)
        on_cuda = any(p.is_cuda for p in params)
        return EffectiveCapabilities(
            intrinsic={k: bool(v) for k, v in self.capabilities.to_dict().items()},
            config_dependent={"differentiable": True, "predict": True},
            state_dependent={
                "has_trainable_parameters": has_trainable,
                "is_training": self.training,
            },
            environment_dependent={"cuda_available": torch.cuda.is_available(), "on_cuda": on_cuda},
        )


Model = NeuralModel
