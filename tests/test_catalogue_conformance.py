"""Systematic catalogue conformance tests: backend-independent schemas, zero drift, and static validation."""

from __future__ import annotations

import dataclasses
import inspect

import pytest

import lambdamodels as lm
from lambdamodels.core import ConfigurationError


def test_every_builtin_component_has_authoritative_schema_with_zero_drift() -> None:
    """Every built-in component must expose a schema synchronized with its real constructor."""
    cat = lm.default_catalog()
    all_descs = cat.list()
    assert len(all_descs) >= 194

    for desc in all_descs:
        schema = cat.schema(desc.id)
        assert schema["type"] == "object", desc.id
        assert "properties" in schema, desc.id
        assert schema.get("x-lambdamodels-id") == desc.id, desc.id

        # Verify zero schema drift against live constructor/dataclass when backend is installed
        cfg_cls = cat.resolve_config_class(desc)
        if cfg_cls is not None and dataclasses.is_dataclass(cfg_cls):
            expected_params = {f.name for f in dataclasses.fields(cfg_cls)}
        else:
            try:
                target = cat.resolve_target(desc.id)
            except ImportError:
                continue
            sig = inspect.signature(target)
            expected_params = {
                name
                for name, p in sig.parameters.items()
                if name != "self"
                and p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
            }
            if desc.id.startswith("classical."):
                from lambdamodels.models.classical.sklearn_estimators import SklearnEstimator

                algo = desc.id.removeprefix("classical.")
                if algo in SklearnEstimator.ALGORITHMS:
                    import importlib

                    mod_name, cls_name, _, _, _ = SklearnEstimator.ALGORITHMS[algo]
                    backend_cls = getattr(importlib.import_module(mod_name), cls_name)
                    backend_sig = inspect.signature(backend_cls)
                    expected_params |= {
                        name
                        for name, p in backend_sig.parameters.items()
                        if name not in {"self", "random_state", "n_jobs"}
                        and p.kind
                        not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
                    }
        if desc.id.startswith("classical."):
            # Installed scikit-learn minor versions may deprecate/remove optional kwargs
            # (e.g. LogisticRegression.multi_class removed in sklearn 1.9); verify all
            # currently supported parameters are covered by the static schema.
            assert expected_params <= set(schema["properties"]), (
                f"Schema drift detected for {desc.id}: missing={sorted(expected_params - set(schema['properties']))}"
            )
        else:
            assert set(schema["properties"]) == expected_params, (
                f"Schema drift detected for {desc.id}: "
                f"schema={sorted(schema['properties'])}, actual={sorted(expected_params)}"
            )


@pytest.mark.parametrize(
    ("component_id", "bad_params", "expected_code"),
    [
        ("neural.gcn", {}, "MISSING_REQUIRED_PARAMETERS"),
        ("neural.gcn", {"in_channels": -5, "out_channels": 4}, "OUT_OF_RANGE"),
        ("neural.gcn", {"in_channels": 8, "out_channels": 4, "bogus_flag": True}, "UNKNOWN_PARAMETERS"),
        ("ot.fgw", {"alpha": 2.5}, "OUT_OF_RANGE"),
        ("ot.fgw", {"alpha": -0.1}, "OUT_OF_RANGE"),
        ("ot.fgw_barycenter", {"n_support": 5, "alpha": 1.5}, "OUT_OF_RANGE"),
        (
            "neural.mlp",
            {
                "in_features": 8,
                "out_features": 2,
                "hidden_layers": [{"units": 16, "activation": "nonexistent_act"}],
            },
            "UNKNOWN_SUBCOMPONENT",
        ),
        (
            "neural.mlp",
            {
                "in_features": 8,
                "out_features": 2,
                "hidden_layers": [{"units": 16, "normalization": "nonexistent_norm"}],
            },
            "UNKNOWN_SUBCOMPONENT",
        ),
        ("neural.mlp", {"in_features": 8, "out_features": 2, "dropout": -0.2}, "INVALID_CONFIGURATION"),
        ("neural.transformer_encoder", {"in_features": 8, "d_model": 15, "num_heads": 4}, "INCOMPATIBLE_ATTENTION_DIMS"),
        ("clustering.agglomerative", {"n_clusters": 2, "linkage": "ward", "distance": "manhattan"}, "INCOMPATIBLE_CLUSTERING_DISTANCE"),
        ("clustering.kmeans", {"n_clusters": 2, "distance": "cosine"}, "INCOMPATIBLE_CLUSTERING_DISTANCE"),
        ("preprocessing.simple_imputer", {"strategy": "invalid_strategy"}, "INVALID_ENUM_VALUE"),
    ],
)
def test_static_validation_rejects_known_invalid_configurations(
    component_id: str,
    bad_params: dict[str, object],
    expected_code: str,
) -> None:
    cat = lm.default_catalog()
    with pytest.raises(ConfigurationError) as exc_info:
        cat.validate(component_id, bad_params)
    assert exc_info.value.code == expected_code


def test_every_builtin_schema_default_satisfies_its_own_schema_and_validator() -> None:
    """Every declared default across all 194 built-in components must pass its own schema and validator."""
    from jsonschema import Draft202012Validator

    cat = lm.default_catalog()
    for desc in cat.list():
        schema = cat.schema(desc.id)
        for pname, prop in schema.get("properties", {}).items():
            if "default" in prop:
                errs = list(Draft202012Validator(prop).iter_errors(prop["default"]))
                assert not errs, (
                    f"{desc.id}.{pname} default {prop['default']!r} violates its own schema: {errs[0].message}"
                )
        if not schema.get("required"):
            defaults = {
                k: p["default"] for k, p in schema.get("properties", {}).items() if "default" in p
            }
            cat.validate(desc.id, defaults)

    # Explicit regression checks for CELU/ELU/Snake alpha > 0 and Ridge/Lasso alpha >= 0
    for cid, params in (
        ("activation.celu", {"alpha": 1.0}),
        ("activation.celu", {"alpha": 2.0}),
        ("activation.elu", {"alpha": 2.5}),
        ("activation.snake", {"alpha": 3.0}),
        ("classical.ridge_regressor", {"alpha": 1.0}),
        ("classical.svc", {"max_iter": -1}),
    ):
        cat.validate(cid, params)

    for cid, bad in (
        ("activation.celu", {"alpha": 0.0}),
        ("activation.celu", {"alpha": -1.0}),
    ):
        with pytest.raises(ConfigurationError) as exc_info:
            cat.validate(cid, bad)
        assert exc_info.value.code == "OUT_OF_RANGE"
