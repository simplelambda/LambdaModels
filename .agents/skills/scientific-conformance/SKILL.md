---
name: scientific-conformance
description: Design and run scientific correctness, numerical stability, determinism, equivariance, and invariance verification tests for LambdaModels components.
---

# Skill: Scientific Conformance Verification

## When to Use
Use this skill before finalizing any new or modified model, operator, transform, clustering algorithm, or optimal-transport method.

## Verification Checklist
1. **Static & Backend-Independent Validation**:
   - `default_catalog().validate(spec)` rejects wrong types (`bias="false"`, `bool` for `int`), `None` on non-nullable fields, out-of-range bounds, unknown parameters, and invalid nested subcomponent kwargs—without importing `torch` or `sklearn`.
2. **Mathematical & Structural Properties** (use helpers in `src/lambdamodels/conformance/`):
   - Shapes and finite outputs (`torch.isfinite` / `np.isfinite`).
   - Gradient flow through all trainable parameters (neural models/operators).
   - Permutation invariance/equivariance (sets, graphs, pooling).
   - SE(3)/SO(3) invariance or equivariance (geometric/equivariant models).
   - Metric axioms (non-negativity, identity, symmetry, triangle inequality) for distances.
3. **Determinism & RNG Isolation**:
   - Identical seeds/generators produce reproducible outputs without mutating global NumPy or PyTorch RNG state.
4. **Honest Reporting**:
   - Never claim an optional backend (`POT`, `safetensors`, `skops`, `xgboost`, CUDA) is verified unless tests actually executed against it.

## Commands
```bash
pytest -v tests/test_catalogue_conformance.py tests/test_production_readiness.py
```
