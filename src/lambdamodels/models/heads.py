"""Reusable task heads, encoder-head composition, and structured representation routing."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from lambdamodels.core.errors import ConfigurationError
from lambdamodels.models.base import NeuralModel
from lambdamodels.models.dense.MLP import MLP


def _subcomponent_config(module: nn.Module, role: str) -> dict[str, Any]:
    if hasattr(module, "get_config") and callable(module.get_config):
        return module.get_config()
    raise ConfigurationError(
        f"Submodule {role!r} ({type(module).__name__}) does not expose get_config() "
        "and cannot be represented declaratively."
    )


class _MLPHead(NeuralModel):
    """Shared base for lightweight linear or MLP task heads with live get_config()."""

    _component_type: str = ""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        hidden: int | list[int] | None = None,
        activation: str = "gelu",
        normalization: str = "identity",
        dropout: float = 0.0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self._hidden = list(hidden) if isinstance(hidden, (list, tuple)) else hidden
        self._activation = activation
        self._normalization = normalization
        self._dropout = dropout
        self._bias = bias
        self.head = MLP(
            in_features=in_features,
            out_features=out_features,
            hidden=hidden,
            activation=activation,
            normalization=normalization,
            dropout=dropout,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)

    def get_config(self) -> dict[str, Any]:
        return {
            "type": self._component_type,
            "in_features": self.in_features,
            "out_features": self.out_features,
            "hidden": self._hidden,
            "activation": self._activation,
            "normalization": self._normalization,
            "dropout": self._dropout,
            "bias": self._bias,
        }


class ClassificationHead(_MLPHead):
    """Classification logit head taking ``(*, in_features)`` to ``(*, num_classes)``."""

    _component_type = "head.classification"

    def __init__(
        self,
        in_features: int,
        num_classes: int,
        *,
        hidden: int | list[int] | None = None,
        activation: str = "gelu",
        normalization: str = "identity",
        dropout: float = 0.0,
        bias: bool = True,
    ) -> None:
        super().__init__(
            in_features=in_features,
            out_features=num_classes,
            hidden=hidden,
            activation=activation,
            normalization=normalization,
            dropout=dropout,
            bias=bias,
        )
        self.num_classes = num_classes

    def get_config(self) -> dict[str, Any]:
        cfg = super().get_config()
        cfg.pop("out_features", None)
        cfg["num_classes"] = self.num_classes
        return cfg


class RegressionHead(_MLPHead):
    """Continuous regression head taking ``(*, in_features)`` to ``(*, out_features)``."""

    _component_type = "head.regression"

    def __init__(
        self,
        in_features: int,
        out_features: int = 1,
        *,
        hidden: int | list[int] | None = None,
        activation: str = "gelu",
        normalization: str = "identity",
        dropout: float = 0.0,
        bias: bool = True,
    ) -> None:
        super().__init__(
            in_features=in_features,
            out_features=out_features,
            hidden=hidden,
            activation=activation,
            normalization=normalization,
            dropout=dropout,
            bias=bias,
        )


class ReconstructionHead(_MLPHead):
    """Feature/signal reconstruction head for pretraining or autoencoder decoders."""

    _component_type = "head.reconstruction"

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        hidden: int | list[int] | None = None,
        activation: str = "gelu",
        normalization: str = "identity",
        dropout: float = 0.0,
        bias: bool = True,
    ) -> None:
        super().__init__(
            in_features=in_features,
            out_features=out_features,
            hidden=hidden,
            activation=activation,
            normalization=normalization,
            dropout=dropout,
            bias=bias,
        )


class ProjectionHead(_MLPHead):
    """Projection head (with optional L2 normalization) for contrastive/self-supervised representations."""

    _component_type = "head.projection"

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        hidden: int | list[int] | None = None,
        activation: str = "gelu",
        normalization: str = "layer_norm",
        dropout: float = 0.0,
        l2_normalize: bool = False,
        bias: bool = True,
    ) -> None:
        super().__init__(
            in_features=in_features,
            out_features=out_features,
            hidden=hidden,
            activation=activation,
            normalization=normalization,
            dropout=dropout,
            bias=bias,
        )
        self.l2_normalize = l2_normalize

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.head(x)
        if self.l2_normalize:
            return F.normalize(out, p=2, dim=-1)
        return out

    def get_config(self) -> dict[str, Any]:
        cfg = super().get_config()
        cfg["l2_normalize"] = self.l2_normalize
        return cfg


class EncoderHeadModel(NeuralModel):
    """Composable ``encoder -> head`` architecture with live configuration export.

    Exposes ``encode(*args, **kwargs)`` for intermediate representations and
    dynamically computes ``get_config()`` from its current ``encoder`` and
    ``head`` submodules so both directly constructed models and post-head
    replacements (``model.head = ClassificationHead(...)``) reconstruct accurately.
    """

    def __init__(
        self,
        encoder: nn.Module,
        head: nn.Module,
        *,
        feature_key: str | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(encoder, nn.Module):
            raise TypeError("encoder must be a torch.nn.Module.")
        if not isinstance(head, nn.Module):
            raise TypeError("head must be a torch.nn.Module.")
        self.encoder = encoder
        self.head = head
        self.feature_key = feature_key

    def encode(self, *args: Any, **kwargs: Any) -> Any:
        """Compute intermediate encoder representations."""
        return self.encoder(*args, **kwargs)

    def forward(self, *args: Any, return_features: bool = False, **kwargs: Any) -> Any:
        raw_features = self.encoder(*args, **kwargs)
        if self.feature_key is not None:
            if not isinstance(raw_features, Mapping) or self.feature_key not in raw_features:
                raise KeyError(
                    f"Encoder output did not contain configured feature_key {self.feature_key!r}."
                )
            selected = raw_features[self.feature_key]
        else:
            selected = raw_features
        output = self.head(selected)
        if return_features:
            return {"features": raw_features, "output": output}
        return output

    def get_config(self) -> dict[str, Any]:
        cfg: dict[str, Any] = {
            "type": "neural.encoder_head",
            "encoder": _subcomponent_config(self.encoder, "encoder"),
            "head": _subcomponent_config(self.head, "head"),
        }
        if self.feature_key is not None:
            cfg["feature_key"] = self.feature_key
        return cfg


class StructuredModel(NeuralModel):
    """Composable architecture routing structured encoder outputs to multiple named heads.

    Supports encoders returning either a single ``torch.Tensor`` or a structured
    ``dict[str, torch.Tensor]`` (e.g. ``{"node_features": ..., "graph_features": ..., "coordinates": ...}``)
    and routes each named field via ``routes`` to its target head.
    """

    def __init__(
        self,
        encoder: nn.Module,
        heads: Mapping[str, nn.Module],
        *,
        routes: Mapping[str, str] | None = None,
        return_representations: bool = False,
    ) -> None:
        super().__init__()
        if not isinstance(encoder, nn.Module):
            raise TypeError("encoder must be a torch.nn.Module.")
        if not isinstance(heads, Mapping) or not heads:
            raise ValueError("heads must be a non-empty mapping of name -> nn.Module.")
        for name, mod in heads.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Head names must be non-empty strings.")
            if not isinstance(mod, nn.Module):
                raise TypeError(f"Head {name!r} must be a torch.nn.Module.")
        self.encoder = encoder
        self.heads = nn.ModuleDict(dict(heads))
        self.routes: dict[str, str] = dict(routes or {})
        unknown_routes = set(self.routes) - set(self.heads.keys())
        if unknown_routes:
            raise ValueError(f"routes references unknown head(s): {sorted(unknown_routes)}.")
        self.return_representations = return_representations

    def encode(self, *args: Any, **kwargs: Any) -> Any:
        """Return raw encoder representations."""
        return self.encoder(*args, **kwargs)

    def forward(
        self,
        *args: Any,
        return_representations: bool | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        reps = self.encoder(*args, **kwargs)
        outputs: dict[str, Any] = {}
        for head_name, head_mod in self.heads.items():
            if head_name in self.routes:
                key = self.routes[head_name]
                if not isinstance(reps, Mapping) or key not in reps:
                    raise KeyError(
                        f"Route for head {head_name!r} expected encoder output key {key!r}, "
                        f"available: {sorted(reps.keys()) if isinstance(reps, Mapping) else type(reps).__name__}."
                    )
                head_in = reps[key]
            elif isinstance(reps, Mapping):
                if head_name in reps:
                    head_in = reps[head_name]
                elif "features" in reps:
                    head_in = reps["features"]
                else:
                    raise KeyError(
                        f"No route specified for head {head_name!r} and encoder output keys are {sorted(reps.keys())}."
                    )
            else:
                head_in = reps
            outputs[head_name] = head_mod(head_in)

        include_reps = (
            self.return_representations
            if return_representations is None
            else return_representations
        )
        if include_reps:
            return {"outputs": outputs, "representations": reps}
        return outputs

    def get_config(self) -> dict[str, Any]:
        return {
            "type": "neural.structured_model",
            "encoder": _subcomponent_config(self.encoder, "encoder"),
            "heads": {
                name: _subcomponent_config(mod, f"heads.{name}") for name, mod in self.heads.items()
            },
            "routes": dict(self.routes),
            "return_representations": self.return_representations,
        }
