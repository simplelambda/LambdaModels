"""Implementation of the RMSNorm object."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from lambdamodels.normalizations.Normalization import Normalization


class _FallbackRMSNorm(nn.Module):
    """Pure-PyTorch RMSNorm fallback for PyTorch < 2.4 with matching state_dict keys."""

    def __init__(
        self,
        normalized_shape: int | list[int],
        eps: float | None = None,
        elementwise_affine: bool = True,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.normalized_shape = (
            (normalized_shape,) if isinstance(normalized_shape, int) else tuple(normalized_shape)
        )
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        if elementwise_affine:
            self.weight: nn.Parameter | None = nn.Parameter(
                torch.ones(self.normalized_shape, device=device, dtype=dtype)
            )
        else:
            self.register_parameter("weight", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dims = tuple(range(-len(self.normalized_shape), 0))
        eps = torch.finfo(x.dtype).eps if self.eps is None else self.eps
        rms = torch.rsqrt(x.pow(2).mean(dim=dims, keepdim=True) + eps)
        out = x * rms
        if self.weight is not None:
            out = out * self.weight
        return out


class RMSNorm(Normalization):
    r"""Root Mean Square Layer Normalization.

    RMSNorm normalizes the input using the root mean square value, without
    subtracting the mean.

    Delegates to ``torch.nn.RMSNorm`` on PyTorch >= 2.4 and falls back to an
    equivalent pure-PyTorch implementation with identical ``state_dict`` keys
    on PyTorch 2.3.
    """

    def __init__(
        self,
        normalized_shape: int | Sequence[int],
        eps: float | None = None,
        elementwise_affine: bool = True,
        name: str | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__(name=name)

        resolved_shape = (
            normalized_shape if isinstance(normalized_shape, int) else list(normalized_shape)
        )
        rms_norm = getattr(nn, "RMSNorm", None) or _FallbackRMSNorm
        self.norm = rms_norm(
            normalized_shape=resolved_shape,
            eps=eps,
            elementwise_affine=elementwise_affine,
            device=device,
            dtype=dtype,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x)
