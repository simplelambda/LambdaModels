---
name: create-neural-model
description: Implement a new PyTorch neural architecture in LambdaModels with canonical validation, independent layer state, lazy exports, and catalogue registration.
---

# Skill: Create a Neural Model

## When to Use
Use this skill when adding a new PyTorch neural architecture under `src/lambdamodels/models/<family>/`.

## Required Architecture & Contracts
1. **Subclass `NeuralModel`** (`src/lambdamodels/models/base.py`), which inherits from `torch.nn.Module`.
2. **Preserve native PyTorch semantics**: standard `forward(...)`, autograd, hooks, `state_dict()`, `load_state_dict()`, and `to(device, dtype)`. Never add training loops, optimizers, or general training losses.
3. **Validate all constructor arguments explicitly** (reject non-positive dimensions, booleans passed as ints, out-of-range dropout probabilities, incompatible head divisibility).
4. **Independent module state**: instantiate independent activation/normalization/layer instances per block by default; parameter sharing must be explicit.
5. **No top-level heavy imports** in `__init__.py`; add lazy export entries to `src/lambdamodels/models/__init__.py` via `LazyExports.install(...)`.
6. **Optional typed config**: for complex models, define a frozen dataclass in `src/lambdamodels/config/schema.py` with `from_dict()` and `to_dict()`.

## Steps
1. Create `src/lambdamodels/models/<family>/<ModelName>.py` implementing `NeuralModel`.
2. Add lazy export to `src/lambdamodels/models/__init__.py`.
3. Follow `.agents/skills/register-component/SKILL.md` to register the `ComponentDescriptor` in `src/lambdamodels/registry/builtins.py` and regenerate `src/lambdamodels/registry/builtin_schemas.json` via `python tools/generate_builtin_schemas.py`.
4. Verify with `.agents/skills/scientific-conformance/SKILL.md`: forward shape, finite outputs, backward gradients, `predict()` mode preservation, `get_config()` + `save_neural_model` / `load_neural_model` round-trip, and stale-config detection after architectural mutation.

## Verification
```bash
PYTHONPATH=src python tools/generate_builtin_schemas.py
ruff check src tests examples
pytest -v tests/test_catalogue_conformance.py tests/test_production_readiness.py
```
