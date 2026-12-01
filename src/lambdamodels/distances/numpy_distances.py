"""CPU NumPy/SciPy pairwise vector distances and bounded-memory block iteration (PyTorch-free)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np

SUPPORTED_CPU_METRICS = frozenset(
    {"euclidean", "squared_euclidean", "manhattan", "chebyshev", "minkowski", "cosine"}
)


def _validate_2d(arr: Any, name: str) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float64)
    if out.ndim != 2 or out.shape[0] == 0 or out.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty 2D numeric array, got shape {out.shape}.")
    if not np.isfinite(out).all():
        raise ValueError(f"{name} must contain only finite values.")
    return out


def pairwise_distances_np(
    X: Any,
    Y: Any | None = None,
    *,
    metric: str = "euclidean",
    p: float = 2.0,
) -> np.ndarray:
    """Compute pairwise distances on CPU using NumPy/SciPy without requiring PyTorch.

    Parameters
    ----------
    X : array-like of shape ``(N, F)``
    Y : array-like of shape ``(M, F)`` or ``None`` (defaults to ``X``)
    metric : ``"euclidean"`` | ``"squared_euclidean"`` | ``"manhattan"`` | ``"chebyshev"`` | ``"minkowski"`` | ``"cosine"``
    p : float, default 2.0
        Minkowski order (must be >= 1.0 when ``metric="minkowski"``).
    """
    if metric not in SUPPORTED_CPU_METRICS:
        raise ValueError(
            f"Unsupported metric {metric!r}; expected one of {sorted(SUPPORTED_CPU_METRICS)}."
        )
    if metric == "minkowski" and (isinstance(p, bool) or p < 1.0):
        raise ValueError("Minkowski p must be >= 1.0.")

    A = _validate_2d(X, "X")
    B = A if Y is None else _validate_2d(Y, "Y")
    if A.shape[1] != B.shape[1]:
        raise ValueError(f"Feature dimension mismatch: X has {A.shape[1]}, Y has {B.shape[1]}.")

    if metric == "squared_euclidean":
        sq = np.sum(A * A, axis=1, keepdims=True) + np.sum(B * B, axis=1)[None, :] - 2.0 * (A @ B.T)
        sq = np.maximum(sq, 0.0)
        if Y is None:
            np.fill_diagonal(sq, 0.0)
        return sq
    if metric == "euclidean":
        return np.sqrt(
            pairwise_distances_np(A, B if Y is not None else None, metric="squared_euclidean")
        )
    if metric == "cosine":
        na = np.linalg.norm(A, axis=1, keepdims=True)
        nb = np.linalg.norm(B, axis=1, keepdims=True)
        safe_a = np.where(na > 0, A / np.where(na > 0, na, 1.0), 0.0)
        safe_b = np.where(nb > 0, B / np.where(nb > 0, nb, 1.0), 0.0)
        dist = np.clip(1.0 - safe_a @ safe_b.T, 0.0, 2.0)
        if Y is None:
            np.fill_diagonal(dist, 0.0)
        return dist

    try:
        from scipy.spatial.distance import cdist

        scipy_metric = "cityblock" if metric == "manhattan" else metric
        kwargs: dict[str, Any] = {"p": p} if metric == "minkowski" else {}
        out = cdist(A, B, metric=scipy_metric, **kwargs)
    except ImportError:
        diff = np.abs(A[:, None, :] - B[None, :, :])
        if metric == "manhattan":
            out = diff.sum(axis=-1)
        elif metric == "chebyshev":
            out = diff.max(axis=-1)
        else:
            out = np.power(np.power(diff, p).sum(axis=-1), 1.0 / p)
    if Y is None:
        np.fill_diagonal(out, 0.0)
    return out


def pairwise_distance_blocks_np(
    X: Any,
    Y: Any | None = None,
    *,
    metric: str = "euclidean",
    p: float = 2.0,
    block_size: int = 64,
) -> Iterator[tuple[slice, slice, np.ndarray]]:
    """Yield ``(row_slice, col_slice, block_distances)`` without materializing a full dense matrix."""
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 1:
        raise ValueError("block_size must be a positive integer.")
    A = _validate_2d(X, "X")
    B = A if Y is None else _validate_2d(Y, "Y")
    if A.shape[1] != B.shape[1]:
        raise ValueError(f"Feature dimension mismatch: X has {A.shape[1]}, Y has {B.shape[1]}.")
    n, m = A.shape[0], B.shape[0]
    for i in range(0, n, block_size):
        row_sl = slice(i, min(i + block_size, n))
        for j in range(0, m, block_size):
            col_sl = slice(j, min(j + block_size, m))
            block = pairwise_distances_np(A[row_sl], B[col_sl], metric=metric, p=p)
            if Y is None and i == j:
                np.fill_diagonal(block, 0.0)
            yield row_sl, col_sl, block
