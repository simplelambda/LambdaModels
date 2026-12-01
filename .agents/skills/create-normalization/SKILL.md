---
name: create-normalization
description: Add a normalization layer in LambdaModels with PyTorch version compatibility, strict validation, and registry registration.
---

# Skill: Create a Normalization Operator

## When to Use
Use this skill when adding a normalization layer under `src/lambdamodels/normalizations/`.

## Required Architecture & Contracts
1. **Subclass `Normalization`** (`src/lambdamodels/normalizations/Normalization.py`).
2. **PyTorch 2.3+ compatibility**: do not rely on PyTorch 2.4+-only modules without a verified fallback (see `src/lambdamodels/normalizations/RMSNorm.py`).
3. **Strict parameter validation**: validate `eps > 0`, positive feature/channel counts, boolean flags, and expose them via `extra_repr()` so `architecture_fingerprint(module)` captures them.
4. **Lazy exports**: expose lazily in `src/lambdamodels/normalizations/__init__.py`.

## Steps
1. Implement `src/lambdamodels/normalizations/<NormName>.py` and register in `src/lambdamodels/normalizations/__init__.py`.
2. Register in `src/lambdamodels/registry/builtins.py` (`category="normalization"`) and regenerate `builtin_schemas.json`.
3. Test train/eval behavior, gradient flow, `predict_module()` mode preservation, and schema validation.
