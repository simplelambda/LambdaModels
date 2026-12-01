---
name: create-classical-estimator
description: Add a self-fitting classical estimator in LambdaModels with native scikit-learn interoperability, explicit seed/threads, and conditional predict_proba.
---

# Skill: Create a Classical Estimator

## When to Use
Use this skill when adding a new self-fitting classical estimator (scikit-learn or optional boosting backend) under `src/lambdamodels/models/classical/`.

## Required Architecture & Contracts
1. **Extend `ClassicalEstimator`** (`src/lambdamodels/models/classical/base.py`) or add an entry to `SklearnEstimator.ALGORITHMS` (`src/lambdamodels/models/classical/sklearn_estimators.py`) or `src/lambdamodels/models/classical/boosting.py`.
2. **Native scikit-learn compatibility**:
   - Store `__init__` parameters verbatim (required for `sklearn.base.clone`).
   - Declare classifier vs regressor accurately in `CLASSIFIER_ALGORITHMS` (`_estimator_type` and `__sklearn_tags__`).
   - Expose `predict_proba` **only** when supported by both algorithm and configuration (never add a dummy `predict_proba` that raises at runtime).
3. **Explicit resource controls**: use `seed` and `threads`; never allow hidden `random_state` or `n_jobs` overrides in `parameters`.
4. **Lazy backend imports**: never import `sklearn`, `xgboost`, `lightgbm`, or `catboost` at module import time; resolve backend classes inside `_resolve_backend_class()`.

## Steps
1. Add the algorithm entry and builder function in `src/lambdamodels/models/classical/sklearn_estimators.py` (or `boosting.py`).
2. Register the descriptor in `src/lambdamodels/registry/builtins.py` (`family=ModelFamily.CLASSICAL`, `category="model"`).
3. Regenerate `src/lambdamodels/registry/builtin_schemas.json` via `python tools/generate_builtin_schemas.py` so backend parameter schemas are embedded statically.
4. Test `fit`, `predict`, `clone`, `is_classifier`/`is_regressor`, `Pipeline`, `ClassifierProtocol` / `ProbabilisticClassifierProtocol`, and `skops` persistence when `skops` is available.
