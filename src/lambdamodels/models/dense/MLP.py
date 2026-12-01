"""Configurable Multi-Layer Perceptron with unified shorthand, typed, and per-layer configs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, TypeAlias

import torch
import torch.nn as nn

from lambdamodels.activations.base import Activation
from lambdamodels.activations.rectifiers import ReLU
from lambdamodels.config.schema import HiddenLayerConfig, MLPConfig, SubcomponentSpec
from lambdamodels.core.errors import ConfigurationError
from lambdamodels.models.base import NeuralModel
from lambdamodels.normalizations.IdentityNorm import IdentityNorm
from lambdamodels.normalizations.Normalization import Normalization
from lambdamodels.registry.factory import ComponentRegistry

ActivationSpec: TypeAlias = (
    type[Activation]
    | str
    | Mapping[str, Any]
    | list[type[Activation] | str | Mapping[str, Any]]
    | None
)
NormalizationSpec: TypeAlias = (
    type[Normalization]
    | str
    | Mapping[str, Any]
    | list[type[Normalization] | str | Mapping[str, Any]]
    | None
)
DropoutSpec: TypeAlias = float | list[float] | None
KwargsSpec: TypeAlias = dict[str, Any] | list[dict[str, Any]] | None


class MLP(NeuralModel):
    r"""Multi-Layer Perceptron with shorthand and per-layer structured configuration.

    Hidden layers apply::

        Linear -> Normalization -> Activation -> Dropout -> Optional residual

    The output layer is a single linear projection ``Linear`` with optional
    ``output_bias`` (defaulting to ``bias``).

    Supports three equivalent construction modes:

    1. Direct Python shorthand (compatible with LambdaForge)::

        MLP(32, 2, hidden=[256, 128], activation=GELU, normalization=LayerNorm, dropout=0.1)

    2. Detailed per-layer specification::

        MLP(
            in_features=32,
            out_features=2,
            hidden_layers=[
                {"units": 256, "activation": "gelu", "normalization": "layer_norm", "dropout": 0.1},
                {"units": 128, "activation": "silu", "normalization": "rms_norm", "dropout": 0.2},
            ],
        )

    3. Typed ``MLPConfig`` / declarative YAML/JSON::

        MLP.from_config(MLPConfig(...))
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        hidden: int | list[int] | None = None,
        activation: ActivationSpec = ReLU,
        normalization: NormalizationSpec = IdentityNorm,
        dropout: DropoutSpec = 0.0,
        residual: bool = False,
        activation_kwargs: KwargsSpec = None,
        normalization_kwargs: KwargsSpec = None,
        bias: bool = True,
        *,
        hidden_layers: Sequence[HiddenLayerConfig | Mapping[str, Any]] | None = None,
        output_bias: bool | None = None,
    ) -> None:
        super().__init__()

        if in_features < 1 or out_features < 1:
            raise ValueError("in_features and out_features must be positive.")
        if hidden is not None and hidden_layers is not None:
            raise ConfigurationError(
                "Specify either 'hidden' or 'hidden_layers', not both.",
                code="MUTUALLY_EXCLUSIVE_OPTIONS",
            )

        self._config_dict: dict[str, Any] | None = None
        layer_specs: list[
            tuple[
                int,
                type[Activation],
                dict[str, Any],
                type[Normalization],
                dict[str, Any],
                float,
                bool,
                bool,
            ]
        ] = []
        serializable_layers: list[dict[str, Any]] = []
        all_serializable = True

        if hidden_layers is not None:
            parsed_layers = [
                layer
                if isinstance(layer, HiddenLayerConfig)
                else HiddenLayerConfig.from_mapping(layer)
                for layer in hidden_layers
            ]
            for layer in parsed_layers:
                assert isinstance(layer.activation, str)
                assert isinstance(layer.normalization, str)
                act_cls = ComponentRegistry.resolve_activation(layer.activation)
                norm_cls = ComponentRegistry.resolve_normalization(layer.normalization)
                layer_bias = bias if layer.bias is None else layer.bias
                layer_res = residual if layer.residual is None else layer.residual
                layer_specs.append(
                    (
                        layer.units,
                        act_cls,
                        dict(layer.activation_kwargs),
                        norm_cls,
                        dict(layer.normalization_kwargs),
                        layer.dropout,
                        layer_bias,
                        layer_res,
                    )
                )
                serializable_layers.append(layer.to_dict())
            hidden_sizes = [layer.units for layer in parsed_layers]
        else:
            if isinstance(hidden, int) and hidden < 0:
                raise ValueError("hidden must be non-negative when given as a count.")
            if hidden is None:
                hidden_sizes = []
            elif isinstance(hidden, int):
                hidden_sizes = (
                    []
                    if hidden == 0
                    else [
                        round(in_features + (out_features - in_features) * i / (hidden + 1))
                        for i in range(1, hidden + 1)
                    ]
                )
            else:
                hidden_sizes = list(hidden)

            n_hidden = len(hidden_sizes)
            if any(size < 1 for size in hidden_sizes):
                raise ValueError("Every hidden layer size must be positive.")

            act_list = self._expand_component_list(activation, ReLU, n_hidden, "activation")
            norm_list = self._expand_component_list(
                normalization, IdentityNorm, n_hidden, "normalization"
            )
            act_kw_list = self._expand_kwargs_list(activation_kwargs, n_hidden, "activation_kwargs")
            norm_kw_list = self._expand_kwargs_list(
                normalization_kwargs, n_hidden, "normalization_kwargs"
            )
            drop_list = self._expand_dropout_list(dropout, n_hidden)

            for i in range(n_hidden):
                act_cls, act_extra, act_name = self._resolve_component(act_list[i], is_norm=False)
                norm_cls, norm_extra, norm_name = self._resolve_component(
                    norm_list[i], is_norm=True
                )
                merged_act_kw = {**act_extra, **act_kw_list[i]}
                merged_norm_kw = {**norm_extra, **norm_kw_list[i]}
                layer_specs.append(
                    (
                        hidden_sizes[i],
                        act_cls,
                        merged_act_kw,
                        norm_cls,
                        merged_norm_kw,
                        drop_list[i],
                        bias,
                        residual,
                    )
                )
                if act_name is not None and norm_name is not None:
                    serializable_layers.append(
                        HiddenLayerConfig(
                            units=hidden_sizes[i],
                            activation=act_name,
                            normalization=norm_name,
                            dropout=drop_list[i],
                            activation_kwargs=merged_act_kw,
                            normalization_kwargs=merged_norm_kw,
                        ).to_dict()
                    )
                else:
                    all_serializable = False

        sizes = [in_features] + hidden_sizes + [out_features]
        self.linears = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.activations = nn.ModuleList()
        self.dropouts = nn.ModuleList()
        self._layer_residuals: list[bool] = []

        for i, (
            layer_out,
            act_cls,
            act_kw,
            norm_cls,
            norm_kw,
            drop_p,
            layer_bias,
            layer_res,
        ) in enumerate(layer_specs):
            layer_in = sizes[i]
            self.linears.append(nn.Linear(layer_in, layer_out, bias=layer_bias))
            norm_factory: Any = norm_cls
            self.norms.append(norm_factory(layer_out, **norm_kw))
            self.activations.append(act_cls(**act_kw))
            self.dropouts.append(nn.Dropout(p=drop_p) if drop_p > 0 else nn.Identity())
            self._layer_residuals.append(layer_res)

        resolved_out_bias = bias if output_bias is None else output_bias
        self.output = nn.Linear(sizes[-2], sizes[-1], bias=resolved_out_bias)
        self.sizes = sizes
        self.use_residual = residual

        if all_serializable:
            cfg: dict[str, Any] = {
                "type": "neural.mlp",
                "in_features": in_features,
                "out_features": out_features,
                "hidden_layers": serializable_layers,
                "residual": residual,
                "bias": bias,
            }
            if output_bias is not None:
                cfg["output_bias"] = output_bias
            self._config_dict = cfg

    @classmethod
    def from_config(cls, config: MLPConfig | Mapping[str, Any]) -> MLP:
        """Construct an MLP from a typed ``MLPConfig`` or declarative mapping."""
        cfg = config if isinstance(config, MLPConfig) else MLPConfig.from_dict(config)
        return cls(
            in_features=cfg.in_features,
            out_features=cfg.out_features,
            hidden_layers=cfg.resolved_layers,
            residual=cfg.residual,
            bias=cfg.bias,
            output_bias=cfg.output_bias,
        )

    def get_config(self) -> dict[str, Any]:
        """Return canonical JSON/YAML-serializable configuration."""
        if self._config_dict is None:
            raise ConfigurationError(
                "MLP was constructed with non-serializable custom Python component classes."
            )
        import copy

        return copy.deepcopy(self._config_dict)

    @staticmethod
    def _expand_component_list(spec: Any, default: Any, n_hidden: int, name: str) -> list[Any]:
        if spec is None:
            return [default] * n_hidden
        if isinstance(spec, (type, str, Mapping)):
            return [spec] * n_hidden
        items = list(spec)
        if len(items) != n_hidden:
            raise ValueError(f"{name} must contain exactly {n_hidden} values.")
        return items

    @staticmethod
    def _expand_kwargs_list(spec: KwargsSpec, n_hidden: int, name: str) -> list[dict[str, Any]]:
        if spec is None:
            return [{} for _ in range(n_hidden)]
        if isinstance(spec, dict):
            return [dict(spec) for _ in range(n_hidden)]
        items = [dict(item) for item in spec]
        if len(items) != n_hidden:
            raise ValueError(f"{name} must contain exactly {n_hidden} values.")
        return items

    @staticmethod
    def _expand_dropout_list(spec: DropoutSpec, n_hidden: int) -> list[float]:
        if spec is None:
            values = [0.0] * n_hidden
        elif isinstance(spec, bool):
            raise TypeError("dropout must be a float, list of floats, or None.")
        elif isinstance(spec, (int, float)):
            values = [float(spec)] * n_hidden
        else:
            values = [float(p) for p in spec]
        if len(values) != n_hidden:
            raise ValueError(f"dropout must contain exactly {n_hidden} values.")
        if any(not 0.0 <= p < 1.0 for p in values):
            raise ValueError("dropout probabilities must be in [0, 1).")
        return values

    @staticmethod
    def _resolve_component(
        spec: Any, *, is_norm: bool
    ) -> tuple[type[Any], dict[str, Any], str | None]:
        resolver = (
            ComponentRegistry.resolve_normalization
            if is_norm
            else ComponentRegistry.resolve_activation
        )
        if isinstance(spec, Mapping):
            parsed = SubcomponentSpec.parse(spec)
            return resolver(parsed.name), parsed.params, parsed.name
        if isinstance(spec, str):
            return resolver(spec), {}, spec
        cls = resolver(spec)
        # Try to map built-in classes back to a canonical alias for config export
        aliases = ComponentRegistry.aliases("normalization" if is_norm else "activation")
        target = f"{cls.__module__}:{cls.__name__}"
        name = next((alias for alias, path in aliases.items() if path == target), None)
        return cls, {}, name

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the MLP to an input tensor of shape ``(*, in_features)``."""
        for i in range(len(self.linears)):
            identity = x
            x = self.linears[i](x)
            x = self.norms[i](x)
            x = self.activations[i](x)
            x = self.dropouts[i](x)
            if self._layer_residuals[i] and x.shape == identity.shape:
                x = x + identity
        return self.output(x)
