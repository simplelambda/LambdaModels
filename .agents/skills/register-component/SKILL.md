---
name: register-component
description: Register a component in LambdaModels ComponentCatalog, declare accurate capabilities and optional dependencies, and synchronize builtin_schemas.json with zero drift.
---

# Skill: Register a Component

## When to Use
Use this skill whenever adding, renaming, or modifying a built-in component's constructor signature or metadata.

## Required Metadata (`ComponentDescriptor` in `src/lambdamodels/registry/descriptor.py`)
1. `id`: canonical dotted identifier (`<category>.<slug>`, e.g., `neural.mlp`, `clustering.dbscan`).
2. `target`: string `"module.path:AttrName"` (NEVER import heavy backends directly in `src/lambdamodels/registry/builtins.py`).
3. `family`, `backend`, `learning_mechanism`, `optional_dependencies`, `capabilities` (`CapabilityProfile`).
4. `component_fields`: tuple of parameter names that accept nested declarative `ComponentSpec` mappings.
5. `serializable`: `True` ONLY if the component has a verified safe persistence round-trip; otherwise `False`.

## Steps
1. Add the `ComponentDescriptor` in `src/lambdamodels/registry/builtins.py` (or register via `lambdamodels.components` Python entry points for external packages).
2. Add any domain-specific numeric/enum constraints to `tools/generate_builtin_schemas.py` (`_EXPLICIT_CONSTRAINTS`) and cross-field rules to `src/lambdamodels/config/validators.py`.
3. Regenerate the authoritative backend-independent schema bundle:
   ```bash
   PYTHONPATH=src python tools/generate_builtin_schemas.py
   ```
4. Run schema-drift and static-validation tests:
   ```bash
   pytest -v tests/test_catalogue_conformance.py
   ```
