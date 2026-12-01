"""Generate authoritative backend-independent JSON Schemas for all built-in components.

Run whenever built-in component constructors change so ``builtin_schemas.json``
remains strictly synchronized with the Python source of truth without requiring
heavy optional backends at catalogue-discovery time.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

from lambdamodels.config.schema import schema_from_callable, schema_from_dataclass
from lambdamodels.config.validators import (
    _POSITIVE_INT_FIELDS,
    _PROBABILITY_HALF_OPEN_FIELDS,
    _UNIT_OPEN_FIELDS,
)
from lambdamodels.registry.catalog import default_catalog

# Domain-specific static constraints that Python type hints alone cannot express
_EXPLICIT_CONSTRAINTS: dict[str, dict[str, dict[str, Any]]] = {
    "activation.celu": {
        "alpha": {"type": "number", "exclusiveMinimum": 0.0},
    },
    "activation.elu": {
        "alpha": {"type": "number", "exclusiveMinimum": 0.0},
    },
    "activation.snake": {
        "alpha": {"type": "number", "exclusiveMinimum": 0.0},
    },
    "ot.fgw": {
        "alpha": {"type": "number", "minimum": 0.0, "maximum": 1.0},
    },
    "ot.fgw_barycenter": {
        "alpha": {"type": "number", "minimum": 0.0, "maximum": 1.0},
    },
    "clustering.agglomerative": {
        "linkage": {"enum": ["ward", "complete", "average", "single"]},
        "distance_threshold": {"anyOf": [{"type": "number", "minimum": 0.0}, {"type": "null"}]},
    },
    "clustering.dbscan": {
        "eps": {"type": "number", "exclusiveMinimum": 0.0},
        "min_samples": {"type": "integer", "minimum": 1},
    },
    "clustering.hdbscan": {
        "cluster_selection_epsilon": {"type": "number", "minimum": 0.0},
        "cluster_selection_method": {"enum": ["eom", "leaf"]},
    },
    "clustering.kmeans": {
        "max_iter": {"type": "integer", "minimum": 1},
        "tolerance": {"type": "number", "minimum": 0.0},
    },
    "clustering.kmedoids": {
        "max_iter": {"type": "integer", "minimum": 1},
    },
    "clustering.minibatch_kmeans": {
        "max_iter": {"type": "integer", "minimum": 1},
        "tolerance": {"type": "number", "minimum": 0.0},
        "batch_size": {"type": "integer", "minimum": 1},
    },
    "preprocessing.simple_imputer": {
        "strategy": {"enum": ["mean", "median", "most_frequent", "constant"]},
    },
    "uncertainty.empirical_null_calibrator": {
        "tail": {"enum": ["upper", "lower"]},
    },
    "uncertainty.conformal_interval": {
        "miscoverage": {"type": "number", "exclusiveMinimum": 0.0, "exclusiveMaximum": 1.0},
    },
}


def _enrich_classical_schema(comp_id: str, schema: dict[str, Any]) -> dict[str, Any]:
    """Embed strict backend parameter names for classical scikit-learn estimators."""
    from lambdamodels.models.classical.sklearn_estimators import SklearnEstimator

    algo = comp_id.removeprefix("classical.")
    if algo not in SklearnEstimator.ALGORITHMS:
        return schema
    module_name, class_name, _, _, _ = SklearnEstimator.ALGORITHMS[algo]
    import importlib

    try:
        backend_cls = getattr(importlib.import_module(module_name), class_name)
    except ImportError:
        return schema

    backend_raw = schema_from_callable(backend_cls)
    backend_props = {
        k: v
        for k, v in backend_raw.get("properties", {}).items()
        if k not in {"random_state", "n_jobs"}
    }
    props = dict(schema.get("properties", {}))
    props["parameters"] = {
        "anyOf": [
            {
                "type": "object",
                "properties": backend_props,
                "additionalProperties": False,
            },
            {"type": "null"},
        ],
        "default": None,
    }
    for k, v in backend_props.items():
        props.setdefault(k, v)
    out = dict(schema)
    out["properties"] = props
    out["additionalProperties"] = False
    return out


def _enrich_property(comp_id: str, name: str, prop: dict[str, Any]) -> dict[str, Any]:
    out = dict(prop)
    if name in _POSITIVE_INT_FIELDS and out.get("type") == "integer":
        out.setdefault("minimum", 1)
    elif name in _PROBABILITY_HALF_OPEN_FIELDS and out.get("type") == "number":
        out.setdefault("minimum", 0.0)
        out.setdefault("exclusiveMaximum", 1.0)
    elif (
        name in _UNIT_OPEN_FIELDS
        and comp_id not in {"ot.fgw", "ot.fgw_barycenter"}
        and out.get("type") == "number"
    ):
        out.setdefault("exclusiveMinimum", 0.0)
        out.setdefault("exclusiveMaximum", 1.0)
    elif name == "seed" and out.get("type") == "integer":
        out.setdefault("minimum", 0)
    if comp_id in _EXPLICIT_CONSTRAINTS and name in _EXPLICIT_CONSTRAINTS[comp_id]:
        out.update(_EXPLICIT_CONSTRAINTS[comp_id][name])
    return out


def generate_schemas() -> dict[str, Any]:
    cat = default_catalog()
    schemas: dict[str, Any] = {}
    for desc in cat.list():
        cfg_cls = cat.resolve_config_class(desc)
        if cfg_cls is not None and dataclasses.is_dataclass(cfg_cls):
            raw = schema_from_dataclass(cfg_cls)
        else:
            target = cat.resolve_target(desc.id)
            raw = schema_from_callable(target)

        props = {
            pname: _enrich_property(desc.id, pname, pschema)
            for pname, pschema in raw.get("properties", {}).items()
        }
        for cf in desc.component_fields:
            if cf in props:
                props[cf] = {
                    **props[cf],
                    "x-lambdamodels-component-field": True,
                }
        schema: dict[str, Any] = {
            "type": "object",
            "title": desc.name,
            "description": desc.description,
            "properties": props,
            "additionalProperties": raw.get("additionalProperties", False),
            "x-lambdamodels-id": desc.id,
            "x-lambdamodels-backend": desc.backend.value,
            "x-lambdamodels-schema-version": desc.schema_version,
        }
        if raw.get("required"):
            schema["required"] = list(raw["required"])
        if desc.id.startswith("classical."):
            schema = _enrich_classical_schema(desc.id, schema)
        schemas[desc.id] = schema
    return schemas


def main(argv: list[str] | None = None) -> None:
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Generate or verify LambdaModels builtin_schemas.json.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify builtin_schemas.json matches live constructors without rewriting (exits 1 on drift).",
    )
    parser.add_argument(
        "--ignore-backend-drift",
        action="store_true",
        help="When used with --check, ignore minor scikit-learn version differences in classical.* schemas.",
    )
    args = parser.parse_args(argv)

    out_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "lambdamodels"
        / "registry"
        / "builtin_schemas.json"
    )
    generated = generate_schemas()
    payload = {
        "schema_bundle_version": "lambdamodels-schemas-v1",
        "schemas": generated,
    }
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"

    if args.check:
        if not out_path.exists():
            print(f"ERROR: {out_path} does not exist.", file=sys.stderr)
            sys.exit(1)
        existing_payload = json.loads(out_path.read_text(encoding="utf-8"))
        existing = existing_payload.get("schemas", {})
        diffs = []
        for comp_id in sorted(set(existing) | set(generated)):
            if args.ignore_backend_drift and comp_id.startswith("classical."):
                continue
            if existing.get(comp_id) != generated.get(comp_id):
                diffs.append(comp_id)
        if diffs:
            print(
                f"Schema drift detected in {len(diffs)} component(s): {diffs[:10]}",
                file=sys.stderr,
            )
            sys.exit(1)
        print(f"Schema check PASSED ({len(generated)} components synchronized).")
        return

    out_path.write_text(rendered, encoding="utf-8")
    print(f"Wrote {len(payload['schemas'])} authoritative schemas to {out_path}")


if __name__ == "__main__":
    main()
