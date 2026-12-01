---
name: create-pooling
description: Add a dense masked or sparse batch-indexed pooling operator in LambdaModels with permutation invariance and empty-mask safety.
---

# Skill: Create a Pooling Operator

## When to Use
Use this skill when adding a dense (`src/lambdamodels/pooling/`) or sparse (`src/lambdamodels/pooling/sparse/`) pooling operator.

## Required Architecture & Contracts
1. **Dense pooling**: support optional boolean masks `(B, N)` cleanly; never leak masked elements into mean/sum/max/attention statistics.
2. **Sparse pooling**: accept `(x, batch, num_graphs=None)` without requiring PyTorch Geometric; handle empty graphs safely with finite outputs.
3. **Permutation invariance**: verify that permuting elements within a set/graph yields identical pooled outputs up to floating-point tolerance.
4. **Strict constructor & `extra_repr()`**: no silent `**kwargs`; expose architectural parameters for `architecture_fingerprint(module)`.

## Steps
1. Implement the operator and add lazy export in `src/lambdamodels/pooling/__init__.py`.
2. Register in `src/lambdamodels/registry/builtins.py` (`category="pooling"`) and regenerate `builtin_schemas.json`.
3. Verify permutation invariance, mask isolation, empty-group stability, and gradient flow.
