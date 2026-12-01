---
name: create-activation
description: Add a differentiable PyTorch activation module in LambdaModels with strict constructor validation, extra_repr, and registry registration.
---

# Skill: Create an Activation Operator

## When to Use
Use this skill when adding a new activation function under `src/lambdamodels/activations/`.

## Required Architecture & Contracts
1. **Subclass `Activation`** (`src/lambdamodels/activations/base.py`), which inherits from `torch.nn.Module`.
2. **Strict constructor signature**: NEVER accept silent `**kwargs`; validate all parameter types and bounds explicitly (reject `bool` where `int`/`float` is expected, reject non-finite floats).
3. **Implement `extra_repr()`**: include all configuration parameters so `architecture_fingerprint(module)` detects parameter changes.
4. **Independent instances**: models instantiate one activation per layer; never share mutable activation parameters implicitly.

## Steps
1. Add the class in the appropriate cohesive module under `src/lambdamodels/activations/` and add lazy export in `src/lambdamodels/activations/__init__.py`.
2. Register in `src/lambdamodels/registry/builtins.py` (`category="activation"`, `family=ModelFamily.ACTIVATION`) and regenerate `builtin_schemas.json`.
3. Test forward output shape, gradient flow, invalid parameter rejection, and nested usage in `MLP` / `GCN`.
