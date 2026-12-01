"""Backend-independent static semantic validation for LambdaModels configurations."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from lambdamodels.config.schema import ComponentSpec, SubcomponentSpec
from lambdamodels.core.errors import ConfigurationError

if TYPE_CHECKING:
    from lambdamodels.registry.catalog import ComponentCatalog
    from lambdamodels.registry.descriptor import ComponentDescriptor

_POSITIVE_INT_FIELDS = frozenset(
    {
        "in_features",
        "out_features",
        "in_channels",
        "out_channels",
        "hidden_features",
        "d_model",
        "embedding_dim",
        "embedding_features",
        "num_heads",
        "heads",
        "num_layers",
        "encoder_layers",
        "decoder_layers",
        "num_blocks",
        "depth",
        "num_trees",
        "num_estimators",
        "n_clusters",
        "n_neighbors",
        "min_samples",
        "min_cluster_size",
        "num_codes",
        "code_features",
        "num_relations",
        "scalar_channels",
        "vector_channels",
        "width",
        "modes",
        "kernel_size",
        "patch_size",
        "threads",
        "n_quantiles",
        "num_radial",
        "num_spherical",
        "num_steps",
        "latent_features",
        "num_seeds",
    }
)

_PROBABILITY_HALF_OPEN_FIELDS = frozenset(
    {
        "dropout",
        "feature_dropout",
        "attention_dropout",
        "head_dropout",
        "drop_path_rate",
    }
)

_UNIT_OPEN_FIELDS = frozenset({"miscoverage"})


def _check_positive_int(name: str, value: Any) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ConfigurationError(
            f"Parameter {name!r} must be a positive integer (>= 1), got {value!r}.",
            field=name,
        )


def _check_probability_half_open(name: str, value: Any) -> None:
    if value is None:
        return
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for item in value:
            _check_probability_half_open(name, item)
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ConfigurationError(
            f"Parameter {name!r} must be a finite float in [0, 1).", field=name
        )
    if not 0.0 <= float(value) < 1.0:
        raise ConfigurationError(
            f"Parameter {name!r} must be in [0, 1), got {value!r}.",
            field=name,
        )


def _check_sequence_of_positive_ints(name: str, value: Any) -> None:
    if value is None:
        return
    if isinstance(value, int) and not isinstance(value, bool):
        if value < 0:
            raise ConfigurationError(f"Parameter {name!r} must be >= 0, got {value!r}.", field=name)
        return
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for item in value:
            _check_positive_int(name, item)


def _validate_component_alias(
    catalog: ComponentCatalog,
    field_name: str,
    value: Any,
    category: str,
    *,
    _depth: int = 0,
    _max_depth: int = 16,
) -> None:
    if value is None or isinstance(value, type):
        return
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for item in value:
            _validate_component_alias(
                catalog, field_name, item, category, _depth=_depth, _max_depth=_max_depth
            )
        return
    if isinstance(value, Mapping):
        spec = SubcomponentSpec.parse(value)
        alias = spec.name
        sub_params = spec.params
    elif isinstance(value, SubcomponentSpec):
        alias = value.name
        sub_params = value.params
    elif isinstance(value, str):
        alias = value
        sub_params = None
    else:
        return
    try:
        desc = catalog.describe(alias, category=category)
    except Exception as exc:
        raise ConfigurationError(
            f"Unknown {category} identifier {alias!r} in parameter {field_name!r}.",
            code="UNKNOWN_SUBCOMPONENT",
            field=field_name,
            value=alias,
        ) from exc
    if sub_params:
        catalog.validate(desc.id, sub_params, category=category, _depth=_depth + 1)


def validate_static_semantics(
    catalog: ComponentCatalog,
    descriptor: ComponentDescriptor,
    params: Mapping[str, Any],
    *,
    _depth: int = 0,
    _max_depth: int = 16,
) -> None:
    """Run backend-independent static semantic validation on ``params`` for ``descriptor``."""
    if _depth > _max_depth:
        raise ConfigurationError(
            f"Nested component specification exceeded maximum recursion depth ({_max_depth}).",
            code="RECURSION_LIMIT",
        )

    # 1. Numeric bounds checks
    for key, val in params.items():
        if key in _POSITIVE_INT_FIELDS:
            if key == "heads" and isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
                _check_sequence_of_positive_ints(key, val)
            elif (
                key == "kernel_size"
                and isinstance(val, Sequence)
                and not isinstance(val, (str, bytes))
            ):
                _check_sequence_of_positive_ints(key, val)
            elif (
                key == "patch_size"
                and isinstance(val, Sequence)
                and not isinstance(val, (str, bytes))
            ):
                _check_sequence_of_positive_ints(key, val)
            else:
                _check_positive_int(key, val)
        elif key in _PROBABILITY_HALF_OPEN_FIELDS:
            _check_probability_half_open(key, val)
        elif key == "alpha" and descriptor.id in {"ot.fgw", "ot.fgw_barycenter"}:
            if val is not None:
                if (
                    isinstance(val, bool)
                    or not isinstance(val, (int, float))
                    or not math.isfinite(val)
                    or not (0.0 <= float(val) <= 1.0)
                ):
                    raise ConfigurationError(
                        f"FGW parameter 'alpha' must be finite and in [0.0, 1.0], got {val!r}.",
                        field="alpha",
                    )
        elif key in _UNIT_OPEN_FIELDS:
            if val is not None:
                if (
                    isinstance(val, bool)
                    or not isinstance(val, (int, float))
                    or not math.isfinite(val)
                    or not (0.0 < float(val) < 1.0)
                ):
                    raise ConfigurationError(
                        f"Parameter {key!r} must be in (0, 1), got {val!r}.",
                        field=key,
                    )
        elif key in {"hidden", "hidden_channels", "stage_channels", "blocks_per_stage"}:
            _check_sequence_of_positive_ints(key, val)
        elif key == "eps" and descriptor.id == "clustering.dbscan":
            if (
                val is None
                or isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(val)
                or float(val) <= 0.0
            ):
                raise ConfigurationError(
                    f"DBSCAN parameter 'eps' must be a positive finite number (> 0), got {val!r}.",
                    code="OUT_OF_RANGE",
                    field="eps",
                )
        elif key == "seed" and val is not None:
            if isinstance(val, bool) or not isinstance(val, int) or not (0 <= val < 2**32):
                raise ConfigurationError(
                    f"Parameter 'seed' must be an int in [0, 2^32), got {val!r}.",
                    field="seed",
                )

    # 2. Activation / normalization alias & nested kwargs checks (top-level and nested hidden_layers)
    if "activation" in params:
        _validate_component_alias(
            catalog,
            "activation",
            params["activation"],
            "activation",
            _depth=_depth,
            _max_depth=_max_depth,
        )
        if isinstance(params.get("activation_kwargs"), Mapping) and isinstance(
            params["activation"], str
        ):
            _validate_component_alias(
                catalog,
                "activation_kwargs",
                {"name": params["activation"], **dict(params["activation_kwargs"])},
                "activation",
                _depth=_depth,
                _max_depth=_max_depth,
            )
    if "normalization" in params:
        _validate_component_alias(
            catalog,
            "normalization",
            params["normalization"],
            "normalization",
            _depth=_depth,
            _max_depth=_max_depth,
        )
        if isinstance(params.get("normalization_kwargs"), Mapping) and isinstance(
            params["normalization"], str
        ):
            _validate_component_alias(
                catalog,
                "normalization_kwargs",
                {"name": params["normalization"], **dict(params["normalization_kwargs"])},
                "normalization",
                _depth=_depth,
                _max_depth=_max_depth,
            )
    if (
        "hidden_layers" in params
        and isinstance(params["hidden_layers"], Sequence)
        and not isinstance(params["hidden_layers"], (str, bytes))
    ):
        for idx, layer in enumerate(params["hidden_layers"]):
            if isinstance(layer, Mapping):
                if "activation" in layer:
                    _validate_component_alias(
                        catalog,
                        f"hidden_layers[{idx}].activation",
                        layer["activation"],
                        "activation",
                        _depth=_depth,
                        _max_depth=_max_depth,
                    )
                    if isinstance(layer.get("activation_kwargs"), Mapping) and isinstance(
                        layer["activation"], str
                    ):
                        _validate_component_alias(
                            catalog,
                            f"hidden_layers[{idx}].activation_kwargs",
                            {"name": layer["activation"], **dict(layer["activation_kwargs"])},
                            "activation",
                            _depth=_depth,
                            _max_depth=_max_depth,
                        )
                if "normalization" in layer:
                    _validate_component_alias(
                        catalog,
                        f"hidden_layers[{idx}].normalization",
                        layer["normalization"],
                        "normalization",
                        _depth=_depth,
                        _max_depth=_max_depth,
                    )
                    if isinstance(layer.get("normalization_kwargs"), Mapping) and isinstance(
                        layer["normalization"], str
                    ):
                        _validate_component_alias(
                            catalog,
                            f"hidden_layers[{idx}].normalization_kwargs",
                            {"name": layer["normalization"], **dict(layer["normalization_kwargs"])},
                            "normalization",
                            _depth=_depth,
                            _max_depth=_max_depth,
                        )
            elif hasattr(layer, "activation") and hasattr(layer, "normalization"):
                act_val = (
                    {"name": layer.activation, **dict(layer.activation_kwargs)}
                    if getattr(layer, "activation_kwargs", None) and isinstance(layer.activation, str)
                    else layer.activation
                )
                norm_val = (
                    {"name": layer.normalization, **dict(layer.normalization_kwargs)}
                    if getattr(layer, "normalization_kwargs", None)
                    and isinstance(layer.normalization, str)
                    else layer.normalization
                )
                _validate_component_alias(
                    catalog,
                    f"hidden_layers[{idx}].activation",
                    act_val,
                    "activation",
                    _depth=_depth,
                    _max_depth=_max_depth,
                )
                _validate_component_alias(
                    catalog,
                    f"hidden_layers[{idx}].normalization",
                    norm_val,
                    "normalization",
                    _depth=_depth,
                    _max_depth=_max_depth,
                )

    # 3. Cross-field attention divisibility checks
    for dim_key, head_key in (
        ("d_model", "num_heads"),
        ("embedding_features", "num_heads"),
        ("hidden_channels", "num_heads"),
    ):
        dim_val = params.get(dim_key)
        head_val = params.get(head_key)
        if isinstance(dim_val, int) and isinstance(head_val, int) and head_val > 0:
            if dim_val % head_val != 0:
                raise ConfigurationError(
                    f"{dim_key} ({dim_val}) must be divisible by {head_key} ({head_val}).",
                    code="INCOMPATIBLE_ATTENTION_DIMS",
                    fields=[dim_key, head_key],
                )

    # 4. Clustering + distance static compatibility checks
    if descriptor.id == "clustering.agglomerative":
        linkage = params.get("linkage", "ward")
        distance = params.get("distance", "euclidean")
        if (
            linkage == "ward"
            and isinstance(distance, str)
            and distance.lower().replace("-", "_")
            not in {
                "euclidean",
                "l2",
                "squared_euclidean",
                "sqeuclidean",
            }
        ):
            raise ConfigurationError(
                f"Agglomerative linkage='ward' requires Euclidean distance, not {distance!r}.",
                code="INCOMPATIBLE_CLUSTERING_DISTANCE",
            )
    if descriptor.id in {"clustering.kmeans", "clustering.minibatch_kmeans"}:
        distance = params.get("distance", "euclidean")
        if isinstance(distance, str) and distance.lower().replace("-", "_") not in {
            "euclidean",
            "l2",
            "squared_euclidean",
            "sqeuclidean",
        }:
            raise ConfigurationError(
                f"{descriptor.name} requires Euclidean geometry, not distance={distance!r}.",
                code="INCOMPATIBLE_CLUSTERING_DISTANCE",
            )

    # 5. Classical estimator backend-override check
    if descriptor.family.value == "classical":
        sub_params = params.get("parameters")
        if isinstance(sub_params, Mapping):
            for forbidden in ("random_state", "n_jobs"):
                if forbidden in sub_params:
                    raise ConfigurationError(
                        f"Use explicit 'seed'/'threads' instead of backend parameter {forbidden!r}.",
                        code="RESOURCE_OVERRIDE",
                        field=forbidden,
                    )

    # 6. Validate nested component fields recursively
    for field_name in descriptor.component_fields:
        if field_name not in params or params[field_name] is None:
            continue
        val = params[field_name]
        _validate_nested_value(catalog, field_name, val, _depth=_depth + 1, _max_depth=_max_depth)


def _validate_nested_value(
    catalog: ComponentCatalog,
    field_name: str,
    value: Any,
    *,
    _depth: int,
    _max_depth: int,
) -> None:
    if isinstance(value, ComponentSpec):
        catalog.validate(value, _depth=_depth)
    elif isinstance(value, Mapping):
        if "type" in value:
            catalog.validate(ComponentSpec.from_mapping(value), _depth=_depth)
        else:
            # Mapping of named subcomponents (e.g. MultiTaskModel.heads)
            for sub_key, sub_val in value.items():
                _validate_nested_value(
                    catalog,
                    f"{field_name}.{sub_key}",
                    sub_val,
                    _depth=_depth,
                    _max_depth=_max_depth,
                )
    elif isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            _validate_nested_value(
                catalog, f"{field_name}[{idx}]", item, _depth=_depth, _max_depth=_max_depth
            )
