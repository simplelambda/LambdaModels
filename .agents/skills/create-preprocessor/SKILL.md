---
name: create-preprocessor
description: Add a leak-safe preprocessing transformer in LambdaModels with strict fit/transform separation, lazy sklearn imports, and optional JSON state persistence.
---

# Skill: Create a Preprocessor

## When to Use
Use this skill when adding a preprocessing component under `src/lambdamodels/preprocessing/`.

## Required Architecture & Contracts
1. **Fit/transform discipline**: compute statistics exclusively during `fit(X)` on training data; `transform(X)` must never refit or leak test statistics.
2. **Handle edge cases cleanly**: constant columns (zero variance -> safe scale without `NaN`/`Inf`), unseen categories, missing values, and 1D/2D shape validation.
3. **Lazy backend imports**: never import `sklearn` at package import time.
4. **Honest persistence**:
   - Pure NumPy preprocessors should expose JSON-safe `state_dict()` / `from_state_dict()` (compatible with `save_stateful_component` / `load_stateful_component`) and set `serializable=True`.
   - Adapters without verified fitted-state serialization must set `serializable=False` in `ComponentDescriptor`.

## Steps
1. Implement the preprocessor under `src/lambdamodels/preprocessing/` and export lazily from `src/lambdamodels/preprocessing/__init__.py`.
2. Register in `src/lambdamodels/registry/builtins.py` (`category="preprocessing"`) and regenerate `builtin_schemas.json`.
3. Add fit-on-train / transform-on-test, edge-case, and (if stateful JSON) persistence round-trip tests.
