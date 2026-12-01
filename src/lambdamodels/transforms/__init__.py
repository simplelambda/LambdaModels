"""Unified transformation contracts, reproducible RNG streams, and structured graph/geometric transforms.

- Stateful reproducible RNG sequences: passing ``seed`` at init creates a
  per-instance ``np.random.Generator`` so repeated calls yield distinct,
  reproducible draws without touching global NumPy or PyTorch RNG state.
- Per-call stateless override: pass ``seed=...`` or ``generator=...`` to any
  transform or composition pipeline.
- Seamless composition: ``ComposeTransforms``, ``RandomApply``, and
  ``RandomChoice`` normalize intermediate outputs via ``TransformResult`` so
  masking, geometric, and structured graph transforms compose cleanly while
  preserving masks, index correspondence, metadata, and provenance.
"""

from __future__ import annotations

import copy
import inspect
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal

import numpy as np


class MaskDomain(str, Enum):
    """Explicit structural domain of a mask stored on ``GraphData``."""

    NODE = "node"
    EDGE = "edge"
    GRAPH = "graph"

_STALE_GEOMETRIC_KEYS = frozenset(
    {"edge_distances", "edge_directions", "relative_vectors", "triplets", "angles"}
)


def _is_torch_tensor(x: Any) -> bool:
    return type(x).__module__.startswith("torch") and hasattr(x, "device")


def _is_torch_generator(x: Any) -> bool:
    return type(x).__module__.startswith("torch") and type(x).__name__ == "Generator"


def _validate_generator(generator: Any | None) -> None:
    if generator is None:
        return
    if isinstance(generator, np.random.Generator) or _is_torch_generator(generator):
        return
    raise TypeError(
        f"Unsupported generator type {type(generator).__name__!r}; "
        "expected numpy.random.Generator, torch.Generator, or None."
    )


@dataclass
class TransformResult:
    """Structured output carrying transformed data alongside masks, indices, correspondence, and provenance.

    Explicitly separates:
    - ``original_data``: the initial input before the first transformation step.
    - ``data``: the current transformed representation.
    - ``correspondence``: composed index maps between original and current representations
      (e.g. ``node_current_to_original``, ``node_original_to_current``,
      ``edge_current_to_original``, ``edge_original_to_current``).
    - ``masks``: top-level masks (including cumulative masks aligned to original representation).
    - ``history_masks``: per-step raw masks recorded in execution order with their step name.
    """

    data: Any
    masks: dict[str, Any] = field(default_factory=dict)
    indices: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    provenance: tuple[str, ...] = ()
    original_data: Any | None = None
    correspondence: dict[str, Any] = field(default_factory=dict)
    history_masks: tuple[dict[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if self.original_data is None:
            self.original_data = self.data

    def unwrap(self) -> Any:
        """Return the underlying transformed data object."""
        return self.data

    def original_kept_node_mask(self) -> Any:
        """Return a boolean mask over the *original* nodes indicating which survive in ``data``."""
        if "node_original_to_current" not in self.correspondence:
            raise KeyError("No node correspondence recorded in this TransformResult.")
        o2c = self.correspondence["node_original_to_current"]
        return o2c >= 0

    def align_node_mask_to_current(self, original_mask: Any) -> Any:
        """Index a mask or per-node array defined on the *original* graph into the *current* graph."""
        if "node_current_to_original" not in self.correspondence:
            raise KeyError("No node correspondence recorded in this TransformResult.")
        c2o = self.correspondence["node_current_to_original"]
        return original_mask[c2o]

    def align_node_values_to_original(self, current_values: Any, *, fill_value: Any = 0) -> Any:
        """Scatter per-node values from the *current* graph back into *original* node order."""
        if "node_current_to_original" not in self.correspondence:
            raise KeyError("No node correspondence recorded in this TransformResult.")
        c2o = self.correspondence["node_current_to_original"]
        n_orig = int(self.correspondence["num_original_nodes"])
        if _is_torch_tensor(current_values):
            import torch

            out_shape = (n_orig, *current_values.shape[1:])
            out = torch.full(
                out_shape,
                fill_value,
                dtype=current_values.dtype,
                device=current_values.device,
            )
            out[c2o] = current_values
            return out
        arr = np.asarray(current_values)
        out_np = np.full((n_orig, *arr.shape[1:]), fill_value, dtype=arr.dtype)
        out_np[np.asarray(c2o, dtype=np.int64)] = arr
        return out_np

    def merge(
        self,
        *,
        data: Any,
        masks: Mapping[str, Any] | None = None,
        indices: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
        correspondence: Mapping[str, Any] | None = None,
        step_name: str | None = None,
    ) -> TransformResult:
        """Return a new TransformResult merging auxiliary fields without silent collision."""
        merged_masks = dict(self.masks)
        step_masks_record: dict[str, Any] = {}
        for k, v in (masks or {}).items():
            step_masks_record[k] = v
            key = (
                k if k not in merged_masks else f"{step_name or 'step'}_{len(self.provenance)}_{k}"
            )
            merged_masks[key] = v

        merged_indices = dict(self.indices)
        for k, v in (indices or {}).items():
            key = (
                k
                if k not in merged_indices
                else f"{step_name or 'step'}_{len(self.provenance)}_{k}"
            )
            merged_indices[key] = v

        merged_meta = dict(self.metadata)
        for k, v in (metadata or {}).items():
            merged_meta[k] = v

        merged_corr = dict(self.correspondence)
        for k, v in (correspondence or {}).items():
            merged_corr[k] = v

        new_history = self.history_masks
        if step_masks_record:
            new_history = new_history + (
                {
                    "step": step_name or f"step_{len(self.provenance)}",
                    "step_index": len(self.provenance),
                    "masks": step_masks_record,
                },
            )

        prov = self.provenance + ((step_name,) if step_name else ())
        return TransformResult(
            data=data,
            masks=merged_masks,
            indices=merged_indices,
            metadata=merged_meta,
            provenance=prov,
            original_data=self.original_data,
            correspondence=merged_corr,
            history_masks=new_history,
        )


def _is_integer_array(arr: Any) -> bool:
    if _is_torch_tensor(arr):
        import torch

        return arr.dtype in (
            torch.uint8,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
        )
    np_arr = np.asarray(arr)
    return bool(np.issubdtype(np_arr.dtype, np.integer))


def _array_min_max(arr: Any) -> tuple[int, int]:
    if _is_torch_tensor(arr):
        return int(arr.min().item()), int(arr.max().item())
    np_arr = np.asarray(arr)
    return int(np_arr.min()), int(np_arr.max())


@dataclass
class GraphData:
    """Lightweight structured graph container compatible with PyTorch tensors and NumPy arrays.

    Enforces structural consistency on construction:
    - ``edge_index`` must have shape ``(2, E)``, integer dtype, and all indices in ``[0, num_nodes)``.
    - ``pos``, ``batch``, ``node_ids``, and ``vector_features`` must align with ``num_nodes``.
    - ``edge_attr`` must align with ``num_edges``.
    - Every mask in ``masks`` must align with current ``num_nodes`` (node masks) or ``num_edges`` (edge masks).
    """

    x: Any
    edge_index: Any
    pos: Any | None = None
    edge_attr: Any | None = None
    batch: Any | None = None
    node_ids: Any | None = None
    vector_features: Any | None = None
    masks: dict[str, Any] = field(default_factory=dict)
    mask_domains: dict[str, MaskDomain | str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    num_graphs: int | None = None
    graph_ids: Any | None = None

    def __post_init__(self) -> None:
        if not hasattr(self.x, "shape") or len(self.x.shape) < 1:
            raise ValueError("GraphData.x must be a tensor or ndarray with at least 1 dimension.")
        n = int(self.x.shape[0])

        if not hasattr(self.edge_index, "shape") or len(self.edge_index.shape) != 2:
            raise ValueError(
                f"GraphData.edge_index must have shape (2, E), got {getattr(self.edge_index, 'shape', None)}."
            )
        if int(self.edge_index.shape[0]) != 2:
            raise ValueError(
                f"GraphData.edge_index must have shape (2, E), got {tuple(self.edge_index.shape)}."
            )
        if not _is_integer_array(self.edge_index):
            raise ValueError(
                f"GraphData.edge_index must have an integer dtype, got {getattr(self.edge_index, 'dtype', type(self.edge_index))}."
            )
        e = int(self.edge_index.shape[1])
        if e > 0:
            if n == 0:
                raise ValueError(f"Empty graph (num_nodes=0) cannot contain {e} edge(s).")
            lo, hi = _array_min_max(self.edge_index)
            if lo < 0 or hi >= n:
                raise ValueError(
                    f"GraphData.edge_index values must lie in [0, {n}), got range [{lo}, {hi}]."
                )

        if self.pos is not None:
            if len(self.pos.shape) < 2 or int(self.pos.shape[0]) != n:
                raise ValueError(
                    f"GraphData.pos must have shape (num_nodes={n}, D), got {tuple(self.pos.shape)}."
                )
        if self.edge_attr is not None:
            if len(self.edge_attr.shape) < 1 or int(self.edge_attr.shape[0]) != e:
                raise ValueError(
                    f"GraphData.edge_attr must have leading dimension num_edges={e}, got {tuple(self.edge_attr.shape)}."
                )
        if self.num_graphs is not None:
            if (
                isinstance(self.num_graphs, bool)
                or not isinstance(self.num_graphs, int)
                or self.num_graphs < 0
            ):
                raise ValueError(
                    f"GraphData.num_graphs must be a non-negative integer, got {self.num_graphs!r}."
                )

        if self.batch is not None:
            if len(self.batch.shape) != 1 or int(self.batch.shape[0]) != n:
                raise ValueError(
                    f"GraphData.batch must have shape ({n},), got {tuple(self.batch.shape)}."
                )
            if not _is_integer_array(self.batch):
                raise ValueError("GraphData.batch must have an integer dtype.")
            if n > 0:
                b_lo, b_hi = _array_min_max(self.batch)
                if b_lo < 0:
                    raise ValueError(
                        f"GraphData.batch entries must be non-negative, got min {b_lo}."
                    )
                if self.num_graphs is None:
                    resolved_num_graphs = b_hi + 1
                else:
                    if b_hi >= self.num_graphs:
                        raise ValueError(
                            f"GraphData.batch contains graph index {b_hi} >= num_graphs={self.num_graphs}."
                        )
                    resolved_num_graphs = self.num_graphs
            else:
                resolved_num_graphs = 0 if self.num_graphs is None else self.num_graphs
        else:
            resolved_num_graphs = 1 if self.num_graphs is None else self.num_graphs
        self.num_graphs = resolved_num_graphs

        if self.graph_ids is not None:
            if len(self.graph_ids.shape) != 1 or int(self.graph_ids.shape[0]) != resolved_num_graphs:
                raise ValueError(
                    f"GraphData.graph_ids must have shape ({resolved_num_graphs},), "
                    f"got {tuple(self.graph_ids.shape)}."
                )
        if self.node_ids is not None:
            if len(self.node_ids.shape) != 1 or int(self.node_ids.shape[0]) != n:
                raise ValueError(
                    f"GraphData.node_ids must have shape ({n},), got {tuple(self.node_ids.shape)}."
                )
        if self.vector_features is not None:
            if len(self.vector_features.shape) < 2 or int(self.vector_features.shape[0]) != n:
                raise ValueError(
                    f"GraphData.vector_features must have leading dimension num_nodes={n}, "
                    f"got {tuple(self.vector_features.shape)}."
                )
        if not isinstance(self.masks, dict):
            raise ValueError("GraphData.masks must be a dict.")
        if not isinstance(self.mask_domains, dict):
            raise ValueError("GraphData.mask_domains must be a dict.")

        # Validate & normalize explicit mask domains (never infer domain from mask name or length)
        dangling = set(self.mask_domains) - set(self.masks)
        if dangling:
            raise ValueError(
                f"GraphData.mask_domains contains unknown mask key(s) not present in masks: {sorted(dangling)}."
            )
        normalized_domains: dict[str, MaskDomain] = {}
        for mname, mval in self.masks.items():
            if mname not in self.mask_domains:
                raise ValueError(
                    f"Mask {mname!r} must declare an explicit domain in GraphData.mask_domains "
                    "('node', 'edge', or 'graph')."
                )
            raw_dom = self.mask_domains[mname]
            try:
                dom = raw_dom if isinstance(raw_dom, MaskDomain) else MaskDomain(raw_dom)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid mask domain {raw_dom!r} for mask {mname!r}; expected 'node', 'edge', or 'graph'."
                ) from exc
            normalized_domains[mname] = dom

            if not hasattr(mval, "shape"):
                raise ValueError(
                    f"GraphData.masks[{mname!r}] must be a tensor or ndarray."
                )
            if dom is MaskDomain.NODE:
                if len(mval.shape) < 1 or int(mval.shape[0]) != n:
                    raise ValueError(
                        f"Node mask {mname!r} has shape {tuple(mval.shape)}, expected leading dim num_nodes={n}."
                    )
            elif dom is MaskDomain.EDGE:
                if len(mval.shape) < 1 or int(mval.shape[0]) != e:
                    raise ValueError(
                        f"Edge mask {mname!r} has shape {tuple(mval.shape)}, expected leading dim num_edges={e}."
                    )
            elif dom is MaskDomain.GRAPH:
                if len(mval.shape) == 0:
                    if resolved_num_graphs != 1:
                        raise ValueError(
                            f"Scalar graph mask {mname!r} is only valid for single-graph data (num_graphs={resolved_num_graphs})."
                        )
                elif int(mval.shape[0]) != resolved_num_graphs:
                    raise ValueError(
                        f"Graph mask {mname!r} has shape {tuple(mval.shape)}, expected leading dim num_graphs={resolved_num_graphs}."
                    )
        self.mask_domains = normalized_domains  # type: ignore[assignment]

    def with_mask(self, name: str, mask: Any, *, domain: MaskDomain | str) -> GraphData:
        """Return a new GraphData with ``mask`` registered under an explicit ``domain``."""
        return GraphData(
            x=self.x,
            edge_index=self.edge_index,
            pos=self.pos,
            edge_attr=self.edge_attr,
            batch=self.batch,
            node_ids=self.node_ids,
            vector_features=self.vector_features,
            masks={**self.masks, name: mask},
            mask_domains={**self.mask_domains, name: MaskDomain(domain)},
            metadata=dict(self.metadata),
            num_graphs=self.num_graphs,
            graph_ids=self.graph_ids,
        )

    @property
    def num_nodes(self) -> int:
        return int(self.x.shape[0])

    @property
    def num_edges(self) -> int:
        return int(self.edge_index.shape[1])


class _StochasticTransform:
    """Base mixin providing stateful reproducible RNG streams and per-call seed/generator overrides."""

    def __init__(self, *, seed: int | None = None) -> None:
        self._initial_seed = seed
        self._rng = np.random.default_rng(seed)

    def _resolve_rng(
        self,
        *,
        seed: int | None = None,
        generator: Any | None = None,
    ) -> np.random.Generator:
        _validate_generator(generator)
        if isinstance(generator, np.random.Generator):
            return generator
        if _is_torch_generator(generator):
            import torch

            derived = int(torch.randint(0, 2**31 - 1, (1,), generator=generator).item())
            return np.random.default_rng(derived)
        if seed is not None:
            return np.random.default_rng(seed)
        return self._rng

    def _derive_torch_seed(
        self,
        *,
        seed: int | None = None,
        generator: Any | None = None,
    ) -> int:
        rng = self._resolve_rng(seed=seed, generator=generator)
        return int(rng.integers(0, 2**31 - 1))

    def _resolve_torch_generator(
        self,
        device: Any,
        *,
        seed: int | None = None,
        generator: Any | None = None,
    ) -> Any:
        import torch

        _validate_generator(generator)
        if isinstance(generator, torch.Generator):
            return generator
        gen = torch.Generator(device=device)
        gen.manual_seed(self._derive_torch_seed(seed=seed, generator=generator))
        return gen

    def rng_state(self) -> dict[str, Any]:
        """Return serializable internal NumPy RNG bit-generator state."""
        return copy.deepcopy(dict(self._rng.bit_generator.state))

    def set_rng_state(self, state: dict[str, Any]) -> None:
        """Restore internal NumPy RNG bit-generator state."""
        self._rng.bit_generator.state = copy.deepcopy(state)


class RandomElementMask(_StochasticTransform):
    """Mask random elements independently with probability ``p``."""

    def __init__(
        self, p: float = 0.15, *, mask_value: float = 0.0, seed: int | None = None
    ) -> None:
        super().__init__(seed=seed)
        if not 0.0 <= p <= 1.0:
            raise ValueError("p must be in [0, 1].")
        self.p = float(p)
        self.mask_value = float(mask_value)

    def __call__(
        self,
        x: Any,
        *,
        seed: int | None = None,
        generator: Any | None = None,
        return_result: bool = False,
    ) -> Any:
        raw = x.data if isinstance(x, TransformResult) else x
        if _is_torch_tensor(raw):
            import torch

            gen = self._resolve_torch_generator(raw.device, seed=seed, generator=generator)
            mask: Any = (
                torch.rand(raw.shape, device=raw.device, dtype=torch.float32, generator=gen)
                < self.p
            )
            masked = raw.masked_fill(mask, self.mask_value)
        else:
            arr = np.asarray(raw)
            rng = self._resolve_rng(seed=seed, generator=generator)
            np_mask = rng.random(arr.shape) < self.p
            masked, mask = np.where(np_mask, self.mask_value, arr), np_mask

        if isinstance(x, TransformResult):
            return x.merge(data=masked, masks={"element_mask": mask}, step_name="RandomElementMask")
        if return_result:
            return TransformResult(
                data=masked, masks={"element_mask": mask}, provenance=("RandomElementMask",)
            )
        return masked, mask


class FeatureMask(_StochasticTransform):
    """Mask entire feature columns (last axis) with probability ``p``."""

    def __init__(
        self, p: float = 0.15, *, mask_value: float = 0.0, seed: int | None = None
    ) -> None:
        super().__init__(seed=seed)
        if not 0.0 <= p <= 1.0:
            raise ValueError("p must be in [0, 1].")
        self.p = float(p)
        self.mask_value = float(mask_value)

    def __call__(
        self,
        x: Any,
        *,
        seed: int | None = None,
        generator: Any | None = None,
        return_result: bool = False,
    ) -> Any:
        raw = x.data if isinstance(x, TransformResult) else x
        if _is_torch_tensor(raw):
            import torch

            gen = self._resolve_torch_generator(raw.device, seed=seed, generator=generator)
            col_mask: Any = torch.rand((raw.shape[-1],), device=raw.device, generator=gen) < self.p
            masked = raw.masked_fill(col_mask.expand_as(raw), self.mask_value)
        else:
            arr = np.asarray(raw)
            rng = self._resolve_rng(seed=seed, generator=generator)
            np_col_mask = rng.random(arr.shape[-1]) < self.p
            masked, col_mask = np.where(np_col_mask, self.mask_value, arr), np_col_mask

        if isinstance(x, TransformResult):
            return x.merge(data=masked, masks={"feature_mask": col_mask}, step_name="FeatureMask")
        if return_result:
            return TransformResult(
                data=masked, masks={"feature_mask": col_mask}, provenance=("FeatureMask",)
            )
        return masked, col_mask


class BlockMask(_StochasticTransform):
    """Mask a contiguous segment of length ``block_size`` along ``axis``."""

    def __init__(
        self,
        block_size: int = 4,
        *,
        axis: int = 1,
        mask_value: float = 0.0,
        seed: int | None = None,
    ) -> None:
        super().__init__(seed=seed)
        if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 1:
            raise ValueError("block_size must be a positive integer.")
        self.block_size = block_size
        self.axis = axis
        self.mask_value = float(mask_value)

    def __call__(
        self,
        x: Any,
        *,
        seed: int | None = None,
        generator: Any | None = None,
        return_result: bool = False,
    ) -> Any:
        raw = x.data if isinstance(x, TransformResult) else x
        length = raw.shape[self.axis]
        span = min(self.block_size, length)
        max_start = max(1, length - span + 1)
        if _is_torch_tensor(raw):
            import torch

            gen = self._resolve_torch_generator(raw.device, seed=seed, generator=generator)
            start = int(torch.randint(0, max_start, (1,), device=raw.device, generator=gen).item())
            mask: Any = torch.zeros(raw.shape, dtype=torch.bool, device=raw.device)
            idx = [slice(None)] * raw.ndim
            idx[self.axis] = slice(start, start + span)
            mask[tuple(idx)] = True
            masked = raw.masked_fill(mask, self.mask_value)
        else:
            arr = np.asarray(raw)
            rng = self._resolve_rng(seed=seed, generator=generator)
            start = int(rng.integers(0, max_start))
            np_mask = np.zeros(arr.shape, dtype=bool)
            idx = [slice(None)] * arr.ndim
            idx[self.axis] = slice(start, start + span)
            np_mask[tuple(idx)] = True
            masked, mask = np.where(np_mask, self.mask_value, arr), np_mask

        if isinstance(x, TransformResult):
            return x.merge(data=masked, masks={"block_mask": mask}, step_name="BlockMask")
        if return_result:
            return TransformResult(
                data=masked, masks={"block_mask": mask}, provenance=("BlockMask",)
            )
        return masked, mask


class NodeMask(_StochasticTransform):
    """Mask entire graph nodes ``(N, F)`` with probability ``p``."""

    def __init__(
        self, p: float = 0.15, *, mask_value: float = 0.0, seed: int | None = None
    ) -> None:
        super().__init__(seed=seed)
        if not 0.0 <= p <= 1.0:
            raise ValueError("p must be in [0, 1].")
        self.p = float(p)
        self.mask_value = float(mask_value)

    def __call__(
        self,
        x: Any,
        *,
        seed: int | None = None,
        generator: Any | None = None,
        return_result: bool = False,
    ) -> Any:
        raw = x.data if isinstance(x, TransformResult) else x
        if _is_torch_tensor(raw):
            import torch

            gen = self._resolve_torch_generator(raw.device, seed=seed, generator=generator)
            node_mask: Any = torch.rand((raw.shape[0],), device=raw.device, generator=gen) < self.p
            full_mask = node_mask.view(-1, *([1] * (raw.ndim - 1))).expand_as(raw)
            masked = raw.masked_fill(full_mask, self.mask_value)
        else:
            arr = np.asarray(raw)
            rng = self._resolve_rng(seed=seed, generator=generator)
            np_node_mask = rng.random(arr.shape[0]) < self.p
            np_full_mask = np_node_mask.reshape((-1,) + (1,) * (arr.ndim - 1))
            masked, node_mask = np.where(np_full_mask, self.mask_value, arr), np_node_mask

        if isinstance(x, TransformResult):
            return x.merge(data=masked, masks={"node_mask": node_mask}, step_name="NodeMask")
        if return_result:
            return TransformResult(
                data=masked, masks={"node_mask": node_mask}, provenance=("NodeMask",)
            )
        return masked, node_mask


class EdgeMask(_StochasticTransform):
    """Drop edges from a COO ``edge_index`` of shape ``(2, E)`` with probability ``p``."""

    def __init__(self, p: float = 0.15, *, seed: int | None = None) -> None:
        super().__init__(seed=seed)
        if not 0.0 <= p <= 1.0:
            raise ValueError("p must be in [0, 1].")
        self.p = float(p)

    def __call__(
        self,
        edge_index: Any,
        *,
        seed: int | None = None,
        generator: Any | None = None,
        return_result: bool = False,
    ) -> Any:
        raw = edge_index.data if isinstance(edge_index, TransformResult) else edge_index
        if _is_torch_tensor(raw):
            import torch

            gen = self._resolve_torch_generator(raw.device, seed=seed, generator=generator)
            keep = torch.rand((raw.shape[1],), device=raw.device, generator=gen) >= self.p
            kept: Any = raw[:, keep]
            dropped: Any = ~keep
        else:
            arr = np.asarray(raw)
            rng = self._resolve_rng(seed=seed, generator=generator)
            np_keep = rng.random(arr.shape[1]) >= self.p
            kept, dropped = arr[:, np_keep], ~np_keep

        if isinstance(edge_index, TransformResult):
            return edge_index.merge(
                data=kept, masks={"edge_drop_mask": dropped}, step_name="EdgeMask"
            )
        if return_result:
            return TransformResult(
                data=kept, masks={"edge_drop_mask": dropped}, provenance=("EdgeMask",)
            )
        return kept, dropped


class RandomTranslation(_StochasticTransform):
    """Apply a random translation vector to coordinates."""

    def __init__(self, scale: float = 1.0, *, seed: int | None = None) -> None:
        super().__init__(seed=seed)
        if scale < 0:
            raise ValueError("scale must be non-negative.")
        self.scale = float(scale)

    def __call__(
        self,
        coords: Any,
        *,
        seed: int | None = None,
        generator: Any | None = None,
    ) -> Any:
        raw = coords.data if isinstance(coords, TransformResult) else coords
        if _is_torch_tensor(raw):
            import torch

            gen = self._resolve_torch_generator(raw.device, seed=seed, generator=generator)
            shift = (
                torch.randn((1, raw.shape[-1]), device=raw.device, dtype=raw.dtype, generator=gen)
                * self.scale
            )
            out = raw + shift
        else:
            arr = np.asarray(raw, dtype=np.float64)
            rng = self._resolve_rng(seed=seed, generator=generator)
            np_shift = rng.normal(0.0, self.scale, size=(1, arr.shape[-1]))
            out = arr + np_shift

        if isinstance(coords, TransformResult):
            return coords.merge(data=out, step_name="RandomTranslation")
        return out


class RandomRotation3D(_StochasticTransform):
    """Apply a Haar-uniform random SO(3) rotation matrix to 3D coordinates ``(..., 3)``."""

    def __init__(self, *, seed: int | None = None) -> None:
        super().__init__(seed=seed)

    def _sample_rotation_matrix(
        self,
        *,
        seed: int | None = None,
        generator: Any | None = None,
    ) -> np.ndarray:
        rng = self._resolve_rng(seed=seed, generator=generator)
        mat = rng.normal(size=(3, 3))
        q, r = np.linalg.qr(mat)
        signs = np.sign(np.diag(r))
        signs[signs == 0] = 1.0
        q = q * signs
        if np.linalg.det(q) < 0:
            q[:, 0] = -q[:, 0]
        return q

    def __call__(
        self,
        coords: Any,
        *,
        seed: int | None = None,
        generator: Any | None = None,
    ) -> Any:
        raw = coords.data if isinstance(coords, TransformResult) else coords
        if raw.shape[-1] != 3:
            raise ValueError(f"RandomRotation3D requires last dimension 3, got {raw.shape}.")
        q = self._sample_rotation_matrix(seed=seed, generator=generator)
        if _is_torch_tensor(raw):
            import torch

            rot = torch.as_tensor(q, device=raw.device, dtype=raw.dtype)
            out = raw @ rot.T
        else:
            out = np.asarray(raw, dtype=np.float64) @ q.T

        if isinstance(coords, TransformResult):
            return coords.merge(
                data=out,
                metadata={"rotation_matrix": q},
                step_name="RandomRotation3D",
            )
        return out


class CoordinateNoise(_StochasticTransform):
    """Add isotropic Gaussian perturbation to coordinates."""

    def __init__(self, std: float = 0.05, *, seed: int | None = None) -> None:
        super().__init__(seed=seed)
        if std < 0:
            raise ValueError("std must be non-negative.")
        self.std = float(std)

    def __call__(
        self,
        coords: Any,
        *,
        seed: int | None = None,
        generator: Any | None = None,
    ) -> Any:
        raw = coords.data if isinstance(coords, TransformResult) else coords
        if _is_torch_tensor(raw):
            import torch

            gen = self._resolve_torch_generator(raw.device, seed=seed, generator=generator)
            noise = (
                torch.randn(raw.shape, device=raw.device, dtype=raw.dtype, generator=gen) * self.std
            )
            out = raw + noise
        else:
            arr = np.asarray(raw, dtype=np.float64)
            rng = self._resolve_rng(seed=seed, generator=generator)
            out = arr + rng.normal(0.0, self.std, size=arr.shape)

        if isinstance(coords, TransformResult):
            return coords.merge(data=out, step_name="CoordinateNoise")
        return out


# ---------------------------------------------------------------------------
# Structured Graph & Geometric Transforms
# ---------------------------------------------------------------------------


class GraphEdgeDrop(_StochasticTransform):
    """Drop edges from a ``GraphData`` while synchronously filtering ``edge_attr``."""

    def __init__(self, p: float = 0.15, *, seed: int | None = None) -> None:
        super().__init__(seed=seed)
        if not 0.0 <= p <= 1.0:
            raise ValueError("p must be in [0, 1].")
        self.p = float(p)

    def __call__(
        self,
        graph: GraphData | TransformResult,
        *,
        seed: int | None = None,
        generator: Any | None = None,
    ) -> TransformResult:
        res = graph if isinstance(graph, TransformResult) else TransformResult(data=graph)
        g: GraphData = res.data
        if not isinstance(g, GraphData):
            raise TypeError("GraphEdgeDrop expects a GraphData or TransformResult[GraphData].")

        num_edges = g.num_edges
        if _is_torch_tensor(g.edge_index):
            import torch

            gen = self._resolve_torch_generator(g.edge_index.device, seed=seed, generator=generator)
            keep = torch.rand((num_edges,), device=g.edge_index.device, generator=gen) >= self.p
            new_ei: Any = g.edge_index[:, keep]
            new_ea = g.edge_attr[keep] if g.edge_attr is not None else None
            kept_idx: Any = torch.nonzero(keep, as_tuple=False).reshape(-1)
            dropped_mask: Any = ~keep
        else:
            rng = self._resolve_rng(seed=seed, generator=generator)
            np_keep = rng.random(num_edges) >= self.p
            new_ei = np.asarray(g.edge_index)[:, np_keep]
            new_ea = np.asarray(g.edge_attr)[np_keep] if g.edge_attr is not None else None
            kept_idx = np.flatnonzero(np_keep)
            dropped_mask = ~np_keep

        # Compose edge correspondence relative to original graph
        is_torch = _is_torch_tensor(g.edge_index)
        if "edge_current_to_original" in res.correspondence:
            prev_e2o = res.correspondence["edge_current_to_original"]
            n_orig_edges = int(res.correspondence["num_original_edges"])
        else:
            n_orig_edges = num_edges
            if is_torch:
                import torch

                prev_e2o = torch.arange(num_edges, dtype=torch.long, device=g.edge_index.device)
            else:
                prev_e2o = np.arange(num_edges, dtype=np.int64)

        new_e2o = prev_e2o[kept_idx]
        if is_torch:
            import torch

            new_o2e: Any = torch.full(
                (n_orig_edges,), -1, dtype=torch.long, device=g.edge_index.device
            )
            new_o2e[new_e2o] = torch.arange(
                len(new_e2o), dtype=torch.long, device=g.edge_index.device
            )
        else:
            new_o2e = np.full(n_orig_edges, -1, dtype=np.int64)
            new_o2e[np.asarray(new_e2o, dtype=np.int64)] = np.arange(len(new_e2o), dtype=np.int64)

        # Filter existing edge-domain masks on g using explicit mask_domains
        aligned_masks: dict[str, Any] = {}
        for mname, mval in g.masks.items():
            dom = g.mask_domains[mname]
            if dom == MaskDomain.EDGE:
                if _is_torch_tensor(mval):
                    import torch

                    k_mask = (
                        keep
                        if _is_torch_tensor(g.edge_index)
                        else torch.as_tensor(np_keep, dtype=torch.bool, device=mval.device)
                    )
                    aligned_masks[mname] = mval[k_mask]
                else:
                    k_np = (
                        keep.detach().cpu().numpy()
                        if _is_torch_tensor(g.edge_index)
                        else np_keep
                    )
                    aligned_masks[mname] = np.asarray(mval)[k_np]
            else:
                aligned_masks[mname] = mval

        clean_meta = {k: v for k, v in g.metadata.items() if k not in _STALE_GEOMETRIC_KEYS}
        new_graph = GraphData(
            x=g.x,
            edge_index=new_ei,
            pos=g.pos,
            edge_attr=new_ea,
            batch=g.batch,
            node_ids=g.node_ids,
            vector_features=g.vector_features,
            masks=aligned_masks,
            mask_domains=dict(g.mask_domains),
            metadata=clean_meta,
            num_graphs=g.num_graphs,
            graph_ids=g.graph_ids,
        )
        return res.merge(
            data=new_graph,
            masks={"edge_drop_mask": dropped_mask},
            indices={"kept_edge_indices": kept_idx},
            correspondence={
                "edge_current_to_original": new_e2o,
                "edge_original_to_current": new_o2e,
                "num_original_edges": n_orig_edges,
            },
            step_name="GraphEdgeDrop",
        )


class GraphNodeDrop(_StochasticTransform):
    """Drop nodes from a ``GraphData``, remapping incident edges and preserving node & graph correspondence.

    ``empty_graph_policy`` controls batched behavior when all nodes of a graph are dropped:
    - ``"preserve"`` (default): keeps the original batch graph population (``num_graphs``),
      retaining surviving nodes' original batch indices and keeping ``MaskDomain.GRAPH`` masks
      and ``graph_ids`` unchanged while recording ``empty_graph_mask`` in correspondence.
    - ``"drop"``: removes graphs that become empty, contiguously re-indexing ``batch``,
      filtering ``graph_ids`` and ``MaskDomain.GRAPH`` masks, and updating
      ``graph_current_to_original`` / ``graph_original_to_current`` correspondence.
    - ``"retain_min_nodes"``: ensures each non-empty graph in a batch retains at least
      ``min(min_nodes, count_in_graph)`` nodes.
    """

    def __init__(
        self,
        p: float = 0.15,
        *,
        min_nodes: int = 1,
        empty_graph_policy: Literal["preserve", "drop", "retain_min_nodes"] = "preserve",
        seed: int | None = None,
    ) -> None:
        super().__init__(seed=seed)
        if not 0.0 <= p <= 1.0:
            raise ValueError("p must be in [0, 1].")
        if isinstance(min_nodes, bool) or not isinstance(min_nodes, int) or min_nodes < 0:
            raise ValueError("min_nodes must be a non-negative integer (>= 0).")
        if empty_graph_policy not in {"preserve", "drop", "retain_min_nodes"}:
            raise ValueError(
                "empty_graph_policy must be 'preserve', 'drop', or 'retain_min_nodes'."
            )
        self.p = float(p)
        self.min_nodes = min_nodes
        self.empty_graph_policy = empty_graph_policy

    def __call__(
        self,
        graph: GraphData | TransformResult,
        *,
        seed: int | None = None,
        generator: Any | None = None,
    ) -> TransformResult:
        res = graph if isinstance(graph, TransformResult) else TransformResult(data=graph)
        g: GraphData = res.data
        if not isinstance(g, GraphData):
            raise TypeError("GraphNodeDrop expects a GraphData or TransformResult[GraphData].")

        n = g.num_nodes
        n_graphs = int(g.num_graphs) if g.num_graphs is not None else 1
        is_torch = _is_torch_tensor(g.x)
        rng = self._resolve_rng(seed=seed, generator=generator)
        keep_np = rng.random(n) >= self.p

        batch_np: np.ndarray | None = None
        if g.batch is not None:
            batch_np = (
                g.batch.detach().cpu().numpy().astype(np.int64, copy=False)
                if _is_torch_tensor(g.batch)
                else np.asarray(g.batch, dtype=np.int64)
            )

        if self.empty_graph_policy == "retain_min_nodes" and batch_np is not None and n > 0:
            for gid in range(n_graphs):
                members = np.flatnonzero(batch_np == gid)
                if len(members) == 0:
                    continue
                target_keep = min(self.min_nodes, len(members))
                if int(keep_np[members].sum()) < target_keep:
                    keep_np[members[:target_keep]] = True
        elif self.min_nodes > 0 and int(keep_np.sum()) < min(self.min_nodes, n):
            keep_np[: min(self.min_nodes, n)] = True

        kept_indices_np = np.flatnonzero(keep_np)

        # Track per-graph survival across the batch population
        graph_has_nodes_np = np.zeros(n_graphs, dtype=bool)
        if batch_np is not None:
            if len(kept_indices_np) > 0:
                graph_has_nodes_np[batch_np[kept_indices_np]] = True
        elif n_graphs > 0 and len(kept_indices_np) > 0:
            graph_has_nodes_np[0] = True

        drop_empty_graphs = self.empty_graph_policy == "drop" and g.batch is not None
        if drop_empty_graphs:
            graph_keep_np = graph_has_nodes_np
            kept_graph_indices_np = np.flatnonzero(graph_keep_np)
            new_num_graphs = int(len(kept_graph_indices_np))
            graph_remap_np = np.full(n_graphs, -1, dtype=np.int64)
            graph_remap_np[kept_graph_indices_np] = np.arange(new_num_graphs, dtype=np.int64)
        else:
            graph_keep_np = np.ones(n_graphs, dtype=bool)
            kept_graph_indices_np = np.arange(n_graphs, dtype=np.int64)
            new_num_graphs = n_graphs
            graph_remap_np = np.arange(n_graphs, dtype=np.int64)

        if is_torch:
            import torch

            device = g.x.device
            keep_t = torch.as_tensor(keep_np, dtype=torch.bool, device=device)
            kept_idx: Any = torch.as_tensor(kept_indices_np, dtype=torch.long, device=device)
            remap = torch.full((n,), -1, dtype=torch.long, device=device)
            remap[kept_idx] = torch.arange(len(kept_indices_np), dtype=torch.long, device=device)

            edge_keep = keep_t[g.edge_index[0]] & keep_t[g.edge_index[1]]
            new_ei: Any = remap[g.edge_index[:, edge_keep]]
            new_x = g.x[keep_t]
            new_pos = g.pos[keep_t] if g.pos is not None else None
            new_ea = g.edge_attr[edge_keep] if g.edge_attr is not None else None
            if g.batch is not None:
                surviving_batch = g.batch[keep_t]
                if drop_empty_graphs:
                    g_remap_t = torch.as_tensor(
                        graph_remap_np, dtype=g.batch.dtype, device=g.batch.device
                    )
                    new_batch: Any = g_remap_t[surviving_batch]
                else:
                    new_batch = surviving_batch
            else:
                new_batch = None
            new_vec = g.vector_features[keep_t] if g.vector_features is not None else None
            orig_ids = (
                g.node_ids
                if g.node_ids is not None
                else torch.arange(n, dtype=torch.long, device=device)
            )
            new_ids = orig_ids[keep_t]
            if g.graph_ids is not None:
                if _is_torch_tensor(g.graph_ids):
                    gk_t = torch.as_tensor(
                        graph_keep_np, dtype=torch.bool, device=g.graph_ids.device
                    )
                    new_graph_ids: Any = g.graph_ids[gk_t]
                else:
                    new_graph_ids = np.asarray(g.graph_ids)[graph_keep_np]
            else:
                new_graph_ids = None
            dropped_mask: Any = ~keep_t
            kept_edge_idx: Any = torch.nonzero(edge_keep, as_tuple=False).reshape(-1)
            kept_graph_idx: Any = torch.as_tensor(
                kept_graph_indices_np, dtype=torch.long, device=device
            )
            empty_graph_mask: Any = torch.as_tensor(
                ~graph_has_nodes_np, dtype=torch.bool, device=device
            )
        else:
            remap_np = np.full(n, -1, dtype=np.int64)
            remap_np[kept_indices_np] = np.arange(len(kept_indices_np), dtype=np.int64)
            ei_np = np.asarray(g.edge_index, dtype=np.int64)
            edge_keep_np = keep_np[ei_np[0]] & keep_np[ei_np[1]]
            new_ei = remap_np[ei_np[:, edge_keep_np]]
            new_x = np.asarray(g.x)[keep_np]
            new_pos = np.asarray(g.pos)[keep_np] if g.pos is not None else None
            new_ea = np.asarray(g.edge_attr)[edge_keep_np] if g.edge_attr is not None else None
            if batch_np is not None:
                surviving_batch_np = batch_np[keep_np]
                new_batch = (
                    graph_remap_np[surviving_batch_np] if drop_empty_graphs else surviving_batch_np
                )
            else:
                new_batch = None
            new_vec = (
                np.asarray(g.vector_features)[keep_np] if g.vector_features is not None else None
            )
            orig_ids_np = (
                np.asarray(g.node_ids) if g.node_ids is not None else np.arange(n, dtype=np.int64)
            )
            new_ids = orig_ids_np[keep_np]
            new_graph_ids = (
                np.asarray(g.graph_ids)[graph_keep_np] if g.graph_ids is not None else None
            )
            kept_idx = kept_indices_np
            dropped_mask = ~keep_np
            kept_edge_idx = np.flatnonzero(edge_keep_np)
            kept_graph_idx = kept_graph_indices_np
            empty_graph_mask = ~graph_has_nodes_np

        # Compose node, edge & graph correspondence relative to original graph
        if "node_current_to_original" in res.correspondence:
            prev_n2o = res.correspondence["node_current_to_original"]
            n_orig_nodes = int(res.correspondence["num_original_nodes"])
        else:
            n_orig_nodes = n
            if is_torch:
                import torch

                prev_n2o = torch.arange(n, dtype=torch.long, device=g.x.device)
            else:
                prev_n2o = np.arange(n, dtype=np.int64)

        new_n2o = prev_n2o[kept_idx]
        if is_torch:
            import torch

            new_o2n: Any = torch.full((n_orig_nodes,), -1, dtype=torch.long, device=g.x.device)
            new_o2n[new_n2o] = torch.arange(len(new_n2o), dtype=torch.long, device=g.x.device)
        else:
            new_o2n = np.full(n_orig_nodes, -1, dtype=np.int64)
            new_o2n[np.asarray(new_n2o, dtype=np.int64)] = np.arange(len(new_n2o), dtype=np.int64)

        num_edges = g.num_edges
        if "edge_current_to_original" in res.correspondence:
            prev_e2o = res.correspondence["edge_current_to_original"]
            n_orig_edges = int(res.correspondence["num_original_edges"])
        else:
            n_orig_edges = num_edges
            if is_torch:
                import torch

                prev_e2o = torch.arange(num_edges, dtype=torch.long, device=g.x.device)
            else:
                prev_e2o = np.arange(num_edges, dtype=np.int64)

        new_e2o = prev_e2o[kept_edge_idx]
        if is_torch:
            import torch

            new_o2e: Any = torch.full((n_orig_edges,), -1, dtype=torch.long, device=g.x.device)
            new_o2e[new_e2o] = torch.arange(len(new_e2o), dtype=torch.long, device=g.x.device)
        else:
            new_o2e = np.full(n_orig_edges, -1, dtype=np.int64)
            new_o2e[np.asarray(new_e2o, dtype=np.int64)] = np.arange(len(new_e2o), dtype=np.int64)

        if "graph_current_to_original" in res.correspondence:
            prev_g2o = res.correspondence["graph_current_to_original"]
            n_orig_graphs = int(res.correspondence["num_original_graphs"])
        else:
            n_orig_graphs = n_graphs
            if is_torch:
                import torch

                prev_g2o = torch.arange(n_graphs, dtype=torch.long, device=g.x.device)
            else:
                prev_g2o = np.arange(n_graphs, dtype=np.int64)

        new_g2o = prev_g2o[kept_graph_idx]
        if is_torch:
            import torch

            new_o2g: Any = torch.full((n_orig_graphs,), -1, dtype=torch.long, device=g.x.device)
            new_o2g[new_g2o] = torch.arange(len(new_g2o), dtype=torch.long, device=g.x.device)
        else:
            new_o2g = np.full(n_orig_graphs, -1, dtype=np.int64)
            new_o2g[np.asarray(new_g2o, dtype=np.int64)] = np.arange(len(new_g2o), dtype=np.int64)

        # Filter all existing masks in g.masks strictly by their declared MaskDomain
        aligned_masks: dict[str, Any] = {}
        for mname, mval in g.masks.items():
            dom = g.mask_domains[mname]
            if dom == MaskDomain.EDGE:
                if _is_torch_tensor(mval):
                    import torch

                    ek = (
                        edge_keep
                        if is_torch
                        else torch.as_tensor(edge_keep_np, dtype=torch.bool, device=mval.device)
                    )
                    aligned_masks[mname] = mval[ek]
                else:
                    ek_np = edge_keep.detach().cpu().numpy() if is_torch else edge_keep_np
                    aligned_masks[mname] = np.asarray(mval)[ek_np]
            elif dom == MaskDomain.NODE:
                if _is_torch_tensor(mval):
                    import torch

                    nk = (
                        keep_t
                        if is_torch
                        else torch.as_tensor(keep_np, dtype=torch.bool, device=mval.device)
                    )
                    aligned_masks[mname] = mval[nk]
                else:
                    aligned_masks[mname] = np.asarray(mval)[keep_np]
            elif dom == MaskDomain.GRAPH and drop_empty_graphs and len(mval.shape) >= 1:
                if _is_torch_tensor(mval):
                    import torch

                    gk = torch.as_tensor(graph_keep_np, dtype=torch.bool, device=mval.device)
                    aligned_masks[mname] = mval[gk]
                else:
                    aligned_masks[mname] = np.asarray(mval)[graph_keep_np]
            else:
                aligned_masks[mname] = mval

        clean_meta = {k: v for k, v in g.metadata.items() if k not in _STALE_GEOMETRIC_KEYS}
        new_graph = GraphData(
            x=new_x,
            edge_index=new_ei,
            pos=new_pos,
            edge_attr=new_ea,
            batch=new_batch,
            node_ids=new_ids,
            vector_features=new_vec,
            masks=aligned_masks,
            mask_domains=dict(g.mask_domains),
            metadata=clean_meta,
            num_graphs=new_num_graphs,
            graph_ids=new_graph_ids,
        )
        return res.merge(
            data=new_graph,
            masks={"node_drop_mask": dropped_mask},
            indices={"kept_node_indices": kept_idx, "original_node_ids": new_ids},
            correspondence={
                "node_current_to_original": new_n2o,
                "node_original_to_current": new_o2n,
                "num_original_nodes": n_orig_nodes,
                "edge_current_to_original": new_e2o,
                "edge_original_to_current": new_o2e,
                "num_original_edges": n_orig_edges,
                "graph_current_to_original": new_g2o,
                "graph_original_to_current": new_o2g,
                "num_original_graphs": n_orig_graphs,
                "empty_graph_mask": empty_graph_mask,
            },
            step_name="GraphNodeDrop",
        )


class GraphNodeMask(_StochasticTransform):
    """Mask node features ``graph.x`` in a ``GraphData`` while preserving structure."""

    def __init__(
        self, p: float = 0.15, *, mask_value: float = 0.0, seed: int | None = None
    ) -> None:
        super().__init__(seed=seed)
        self._inner = NodeMask(p=p, mask_value=mask_value, seed=seed)

    def __call__(
        self,
        graph: GraphData | TransformResult,
        *,
        seed: int | None = None,
        generator: Any | None = None,
    ) -> TransformResult:
        res = graph if isinstance(graph, TransformResult) else TransformResult(data=graph)
        g: GraphData = res.data
        if not isinstance(g, GraphData):
            raise TypeError("GraphNodeMask expects a GraphData or TransformResult[GraphData].")
        masked_x, node_mask = self._inner(g.x, seed=seed, generator=generator)
        new_graph = GraphData(
            x=masked_x,
            edge_index=g.edge_index,
            pos=g.pos,
            edge_attr=g.edge_attr,
            batch=g.batch,
            node_ids=g.node_ids,
            vector_features=g.vector_features,
            masks={**g.masks, "node_feature_mask": node_mask},
            mask_domains={**g.mask_domains, "node_feature_mask": MaskDomain.NODE},
            metadata=dict(g.metadata),
            num_graphs=g.num_graphs,
            graph_ids=g.graph_ids,
        )
        return res.merge(
            data=new_graph,
            masks={"node_feature_mask": node_mask},
            step_name="GraphNodeMask",
        )


class GraphRotate3D(_StochasticTransform):
    """Apply a consistent SO(3) rotation to ``graph.pos`` and ``graph.vector_features``.

    Explicitly invalidates stale directional metadata (e.g. cached
    ``edge_directions`` or ``relative_vectors``) while recording the applied
    ``rotation_matrix``.
    """

    def __init__(self, *, seed: int | None = None) -> None:
        super().__init__(seed=seed)
        self._rot = RandomRotation3D(seed=seed)

    def __call__(
        self,
        graph: GraphData | TransformResult,
        *,
        seed: int | None = None,
        generator: Any | None = None,
    ) -> TransformResult:
        res = graph if isinstance(graph, TransformResult) else TransformResult(data=graph)
        g: GraphData = res.data
        if not isinstance(g, GraphData):
            raise TypeError("GraphRotate3D expects a GraphData or TransformResult[GraphData].")
        q = self._rot._sample_rotation_matrix(seed=seed, generator=generator)

        def _apply(arr: Any) -> Any:
            if arr is None:
                return None
            if _is_torch_tensor(arr):
                import torch

                rot_t = torch.as_tensor(q, device=arr.device, dtype=arr.dtype)
                return arr @ rot_t.T
            return np.asarray(arr, dtype=np.float64) @ q.T

        new_pos = _apply(g.pos)
        new_vec = _apply(g.vector_features)
        clean_meta = {
            k: v for k, v in g.metadata.items() if k not in {"edge_directions", "relative_vectors"}
        }
        clean_meta["rotation_matrix"] = q
        new_graph = GraphData(
            x=g.x,
            edge_index=g.edge_index,
            pos=new_pos,
            edge_attr=g.edge_attr,
            batch=g.batch,
            node_ids=g.node_ids,
            vector_features=new_vec,
            masks=dict(g.masks),
            mask_domains=dict(g.mask_domains),
            metadata=clean_meta,
            num_graphs=g.num_graphs,
            graph_ids=g.graph_ids,
        )
        return res.merge(
            data=new_graph,
            metadata={"rotation_matrix": q},
            step_name="GraphRotate3D",
        )


# ---------------------------------------------------------------------------
# Composable Pipelines with Generator Propagation
# ---------------------------------------------------------------------------


def _accepts_generator(fn: Callable[..., Any]) -> bool:
    """Inspect ``fn``'s signature to determine whether it accepts a ``generator`` keyword argument."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == "generator" and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


def _call_transform(
    fn: Callable[..., Any], current: TransformResult, generator: Any | None
) -> TransformResult:
    """Invoke ``fn`` exactly once with explicit signature-based dispatch (no broad TypeError retry)."""
    accepts_gen = _accepts_generator(fn)
    arg = current if isinstance(fn, _StochasticTransform) else current.data
    if generator is not None and accepts_gen:
        out = fn(arg, generator=generator)
    else:
        out = fn(arg)
    if isinstance(out, TransformResult):
        return out
    return current.merge(data=out, step_name=type(fn).__name__)


class ComposeTransforms(_StochasticTransform):
    """Compose masking, geometric, and structured transforms seamlessly via ``TransformResult``."""

    def __init__(
        self, transforms: Sequence[Callable[..., Any]], *, seed: int | None = None
    ) -> None:
        super().__init__(seed=seed)
        self.transforms = tuple(transforms)

    def __call__(
        self,
        x: Any,
        *,
        seed: int | None = None,
        generator: Any | None = None,
    ) -> TransformResult:
        _validate_generator(generator)
        current = x if isinstance(x, TransformResult) else TransformResult(data=x)
        sub_gen: Any | None = (
            generator
            if generator is not None
            else (
                np.random.default_rng(seed)
                if seed is not None
                else (self._rng if self._initial_seed is not None else None)
            )
        )
        for fn in self.transforms:
            current = _call_transform(fn, current, sub_gen)
        return current


class RandomApply(_StochasticTransform):
    """Apply ``transform`` with probability ``p`` using a stateful or caller-supplied RNG."""

    def __init__(
        self,
        transform: Callable[..., Any],
        p: float = 0.5,
        *,
        seed: int | None = None,
    ) -> None:
        super().__init__(seed=seed)
        if not 0.0 <= p <= 1.0:
            raise ValueError("p must be in [0, 1].")
        self.transform = transform
        self.p = float(p)

    def __call__(
        self,
        x: Any,
        *,
        seed: int | None = None,
        generator: Any | None = None,
    ) -> Any:
        _validate_generator(generator)
        rng = self._resolve_rng(seed=seed, generator=generator)
        sub_gen: Any = generator if generator is not None else rng
        if float(rng.random()) < self.p:
            if isinstance(x, TransformResult):
                return _call_transform(self.transform, x, sub_gen)
            if _accepts_generator(self.transform):
                return self.transform(x, generator=sub_gen)
            return self.transform(x)
        return x


class RandomChoice(_StochasticTransform):
    """Randomly select and apply one transform from ``transforms``."""

    def __init__(
        self,
        transforms: Sequence[Callable[..., Any]],
        *,
        seed: int | None = None,
    ) -> None:
        super().__init__(seed=seed)
        if not transforms:
            raise ValueError("RandomChoice requires at least one transform.")
        self.transforms = tuple(transforms)

    def __call__(
        self,
        x: Any,
        *,
        seed: int | None = None,
        generator: Any | None = None,
    ) -> Any:
        _validate_generator(generator)
        rng = self._resolve_rng(seed=seed, generator=generator)
        sub_gen: Any = generator if generator is not None else rng
        idx = int(rng.integers(0, len(self.transforms)))
        chosen = self.transforms[idx]
        if isinstance(x, TransformResult):
            return _call_transform(chosen, x, sub_gen)
        if _accepts_generator(chosen):
            return chosen(x, generator=sub_gen)
        return chosen(x)


__all__ = [
    "BlockMask",
    "ComposeTransforms",
    "CoordinateNoise",
    "EdgeMask",
    "FeatureMask",
    "GraphData",
    "GraphEdgeDrop",
    "GraphNodeDrop",
    "GraphNodeMask",
    "GraphRotate3D",
    "MaskDomain",
    "NodeMask",
    "RandomApply",
    "RandomChoice",
    "RandomElementMask",
    "RandomRotation3D",
    "RandomTranslation",
    "TransformResult",
]
