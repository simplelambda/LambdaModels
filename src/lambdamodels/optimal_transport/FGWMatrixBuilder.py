"""Sequential bounded FGW blocks with optional neutral block persistence and progress hooks."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import nullcontext
from itertools import islice
from types import MappingProxyType
from typing import Any, Protocol, runtime_checkable

import numpy as np

from .FGWMatrixBlock import FGWMatrixBlock
from .FGWMatrixResult import FGWMatrixResult
from .FusedGromovWassersteinDistance import FusedGromovWassersteinDistance
from .matrix_identity import json_digest, measure_digest, solver_descriptor
from .StructuredMeasure import StructuredMeasure


@runtime_checkable
class FGWBlockStore(Protocol):
    """Neutral persistence protocol for resumable FGW block computation.

    External orchestrators (such as LambdaForge ``Work.resume_map``) can adapt
    their own recovery stores to this minimal two-method interface without
    coupling LambdaModels to execution infrastructure.
    """

    def get(self, key: str) -> dict[str, Any] | None:
        """Return a previously persisted block record for ``key``, or ``None``."""
        ...

    def put(self, key: str, record: dict[str, Any]) -> None:
        """Persist a validated block record under ``key``."""
        ...


class InMemoryBlockStore:
    """Simple in-memory ``FGWBlockStore`` implementation for caching and testing."""

    def __init__(self) -> None:
        self._records: dict[str, dict[str, Any]] = {}

    def get(self, key: str) -> dict[str, Any] | None:
        return self._records.get(key)

    def put(self, key: str, record: dict[str, Any]) -> None:
        self._records[key] = record

    def __len__(self) -> int:
        return len(self._records)


def _thread_limit_context(threads: int) -> Any:
    try:
        from threadpoolctl import threadpool_limits

        return threadpool_limits(limits=threads)
    except ImportError:
        return nullcontext()


class FGWMatrixBuilder:
    """Enumerate row-major comparisons, optionally mirroring an explicitly symmetric triangle.

    No hidden concurrency or filesystem protocol. Optional resumability is
    provided through a caller-supplied ``FGWBlockStore`` keyed by exact
    numerical content and solver identity. Failed blocks are not reused.
    Use ``blocks()`` to avoid a dense output; ``build()`` guards dense output
    plus workspace. Budgets are conservative allocation estimates, not hard
    process RSS limits.
    """

    def __init__(
        self,
        distance: FusedGromovWassersteinDistance,
        *,
        block_size: int = 32,
        max_memory_bytes: int = 512 * 1024**2,
        error_policy: str = "raise",
        feature_encoder: Callable[[Any], bytes] | None = None,
        metric_identity: str | None = None,
        threads: int = 1,
    ) -> None:
        if not isinstance(distance, FusedGromovWassersteinDistance):
            raise TypeError("FGWMatrixBuilder requires FusedGromovWassersteinDistance.")
        if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 1:
            raise ValueError("block_size must be a positive integer.")
        if (
            isinstance(max_memory_bytes, bool)
            or not isinstance(max_memory_bytes, int)
            or max_memory_bytes < 1
        ):
            raise ValueError("max_memory_bytes must be a positive integer.")
        if error_policy not in {"raise", "record"}:
            raise ValueError("error_policy must be 'raise' or explicit 'record'.")
        if feature_encoder is not None and not callable(feature_encoder):
            raise TypeError("feature_encoder must be callable or null.")
        if metric_identity is not None and (
            not isinstance(metric_identity, str) or not metric_identity.strip()
        ):
            raise ValueError(
                "metric_identity must be a nonempty authored implementation identifier."
            )
        if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
            raise ValueError("threads must be a positive integer.")
        self.distance, self.block_size = distance, block_size
        self.max_memory_bytes, self.error_policy = max_memory_bytes, error_policy
        self.feature_encoder, self.metric_identity = feature_encoder, metric_identity
        self.threads = threads

    def _collections(
        self,
        objects: Sequence[StructuredMeasure],
        targets: Sequence[StructuredMeasure] | None,
        symmetric: bool,
    ) -> tuple[tuple[StructuredMeasure, ...], tuple[StructuredMeasure, ...]]:
        left = tuple(objects)
        right = left if targets is None else tuple(targets)
        if (
            not left
            or not right
            or any(not isinstance(obj, StructuredMeasure) for obj in (*left, *right))
        ):
            raise ValueError("FGW blocks require nonempty collections of StructuredMeasure.")
        if not isinstance(symmetric, bool) or (symmetric and targets is not None):
            raise ValueError("symmetric=True is only valid for one square collection.")
        return left, right

    def _workspace(
        self, left: Sequence[StructuredMeasure], right: Sequence[StructuredMeasure]
    ) -> int:
        n, m = max(len(obj.structure) for obj in left), max(len(obj.structure) for obj in right)

        def feature_size(obj: StructuredMeasure) -> int:
            if isinstance(obj.features, np.ndarray):
                return int(obj.features.size) * 8
            if isinstance(self.distance.feature_metric, str) and isinstance(obj.features, tuple):
                return 8 * sum(
                    len(row) if isinstance(row, (list, tuple, np.ndarray)) else 1
                    for row in obj.features
                )
            return 0

        feature_bytes = sum(
            max((feature_size(obj) for obj in items), default=0) for items in (left, right)
        )
        return (
            8 * (4 * (n * n + m * m) + 12 * n * m)
            + 2 * feature_bytes
            + self.block_size * 4096
            + (len(left) + len(right)) * 256
        )

    def build(
        self,
        objects: Sequence[StructuredMeasure],
        targets: Sequence[StructuredMeasure] | None = None,
        *,
        symmetric: bool = False,
        block_store: FGWBlockStore | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> FGWMatrixResult:
        """Build square or rectangular matrix; NaN always means an explicit failed comparison."""
        left, right = self._collections(objects, targets, symmetric)
        comparisons = len(left) * len(right) if not symmetric else len(left) * (len(left) + 1) // 2
        n_blocks = (comparisons + self.block_size - 1) // self.block_size
        summary_bytes = 16 * 1024 if self.error_policy == "record" else 4 * 1024
        estimate = (
            16 * len(left) * len(right) + summary_bytes * n_blocks + self._workspace(left, right)
        )
        if estimate > self.max_memory_bytes:
            raise MemoryError(
                "FGW matrix output/diagnostics plus workspace exceeds max_memory_bytes; "
                "use blocks()."
            )
        values = np.full((len(left), len(right)), np.nan)
        summaries = []
        identity = ""
        for block in self.blocks(
            left,
            None if targets is None else right,
            symmetric=symmetric,
            block_store=block_store,
            progress_callback=progress_callback,
        ):
            identity = block.identity
            for (i, j), value in zip(block.pairs, block.values, strict=True):
                values[i, j] = value
                if symmetric:
                    values[j, i] = value
            summaries.append(block.diagnostics)
        return FGWMatrixResult(values, identity, symmetric, tuple(summaries))

    def blocks(
        self,
        objects: Sequence[StructuredMeasure],
        targets: Sequence[StructuredMeasure] | None = None,
        *,
        symmetric: bool = False,
        block_store: FGWBlockStore | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> Iterator[FGWMatrixBlock]:
        """Yield bounded row-major blocks; the caller owns their consumption/publishing."""
        left, right = self._collections(objects, targets, symmetric)
        if self._workspace(left, right) > self.max_memory_bytes:
            raise MemoryError("FGW block workspace exceeds max_memory_bytes.")
        descriptor = solver_descriptor(self.distance, self.metric_identity)
        descriptor["threads"] = self.threads
        descriptor["solver_class"] = (
            f"{type(self.distance).__module__}.{type(self.distance).__qualname__}"
        )
        identity = json_digest(
            {
                "solver": descriptor,
                "symmetric": symmetric,
                "left": [measure_digest(obj, self.feature_encoder) for obj in left],
                "right": [measure_digest(obj, self.feature_encoder) for obj in right],
            }
        )
        pairs = ((i, j) for i in range(len(left)) for j in range(i if symmetric else 0, len(right)))
        completed = 0
        total = len(left) * len(right) if not symmetric else len(left) * (len(left) + 1) // 2
        while chunk := tuple(islice(pairs, self.block_size)):
            expected = [[i, j] for i, j in chunk]
            key = json_digest({"identity": identity, "pairs": expected})

            def valid(
                record: Any, _expected: list[list[int]] = expected, _size: int = len(chunk)
            ) -> bool:
                if not isinstance(record, dict):
                    return False
                try:
                    content = {k: v for k, v in record.items() if k != "sha256"}
                    return (
                        record["identity"] == identity
                        and record["pairs"] == _expected
                        and isinstance(record.get("diagnostics"), dict)
                        and len(record["values"]) == _size
                        and all(
                            isinstance(v, (int, float))
                            and not isinstance(v, bool)
                            and np.isfinite(v)
                            and v >= 0
                            for v in record["values"]
                        )
                        and record["sha256"] == json_digest(content)
                    )
                except (KeyError, TypeError, ValueError):
                    return False

            cached = block_store.get(key) if block_store is not None else None
            if cached is not None and valid(cached):
                record = cached
            else:
                values: list[float | None] = []
                errors: list[dict[str, Any]] = []
                converged, iterations, marginal = 0, 0, 0.0
                for i, j in chunk:
                    try:
                        with _thread_limit_context(self.threads):
                            result = self.distance.solve(left[i], right[j])
                    except (MemoryError, ImportError):
                        raise
                    except Exception as error:
                        if self.error_policy == "raise":
                            raise
                        values.append(None)
                        if len(errors) < 8:
                            errors.append(
                                {
                                    "pair": [i, j],
                                    "type": type(error).__name__,
                                    "message": str(error)[:256],
                                }
                            )
                        continue
                    values.append(result.value)
                    converged += int(result.converged)
                    iterations += result.iterations
                    marginal = max(marginal, result.marginal_error)
                base_record: dict[str, Any] = {
                    "identity": identity,
                    "pairs": expected,
                    "values": values,
                    "diagnostics": {
                        "pairs": len(chunk),
                        "first_pair": expected[0],
                        "last_pair": expected[-1],
                        "failed": values.count(None),
                        "converged": converged,
                        "iterations": iterations,
                        "max_marginal_error": marginal,
                        "errors": errors,
                    },
                }
                record = {**base_record, "sha256": json_digest(base_record)}
                if block_store is not None and valid(record):
                    block_store.put(key, record)

            yield FGWMatrixBlock(
                chunk,
                np.array([np.nan if v is None else v for v in record["values"]]),
                identity,
                MappingProxyType(record["diagnostics"]),
            )
            completed += len(chunk)
            if progress_callback is not None:
                progress_callback(completed, total)
