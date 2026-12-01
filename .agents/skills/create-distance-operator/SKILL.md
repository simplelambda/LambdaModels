---
name: create-distance-operator
description: Implement a differentiable PyTorch or NumPy distance, kernel, or similarity operator in LambdaModels with mathematical invariant verification.
---

# Skill: Create a Distance, Kernel, or Similarity Operator

## When to Use
Use this skill when adding a vector or structured dissimilarity operator under `src/lambdamodels/distances/`, `src/lambdamodels/kernels/`, or `src/lambdamodels/similarities/`.

## Required Architecture & Contracts
1. **Differentiable PyTorch operators** subclass `torch.nn.Module` (or `Distance` / `Kernel` / `Similarity` base) and validate parameters (e.g., `p >= 1` for Minkowski, positive bandwidth/lengthscale, strict constructor signatures without silent `**kwargs`).
2. **Pure NumPy CPU operators** live in `src/lambdamodels/distances/numpy_distances.py` with zero `torch` imports so clustering and optimal transport work without PyTorch.
3. **Mathematical invariants** (verified via `lambdamodels.conformance`):
   - Non-negativity: `d(x, y) >= 0`
   - Identity of indiscernibles: `d(x, x) == 0`
   - Symmetry: `d(x, y) == d(y, x)` (for symmetric metrics)
   - Triangle inequality: `d(x, z) <= d(x, y) + d(y, z)` (for true metrics)
   - Numerical stability: no `NaN`/`Inf` gradients at `x == y` (use safe epsilon clamping where needed).

## Steps
1. Implement the operator and add lazy export in the package `__init__.py`.
2. Register in `src/lambdamodels/registry/builtins.py` and regenerate `builtin_schemas.json`.
3. Add mathematical invariant and gradient finiteness tests.
