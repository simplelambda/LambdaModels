---
name: implement-serialization
description: Implement or verify safe, manifest-checked persistence for neural models, classical estimators, or JSON-stateful components in LambdaModels.
---

# Skill: Implement Safe Serialization

## When to Use
Use this skill when adding persistence support to a component or verifying artifact round-trips under `src/lambdamodels/persistence/`.

## Required Persistence Guarantees
1. **No unrestricted `pickle`**:
   - Neural models: `save_neural_model` / `load_neural_model` (`safetensors` preferred with shared-tensor deduplication, or `torch.load(..., weights_only=True)`).
   - Classical estimators: `save_classical_model` / `inspect_classical_artifact` / `load_classical_model` via `skops` with explicit caller-approved `trusted_types`.
   - JSON-stateful components: `save_stateful_component` / `load_stateful_component` via `state_dict()` + `from_state_dict()`.
2. **Full artifact integrity (`lambdamodels-artifact-v3` / `arch-fp-v2`)**:
   - Atomic directory staging (`atomic_artifact_dir`).
   - SHA-256 + byte-size verification for **every** file (`config.json`, weights/state) BEFORE deserialization.
   - Path-traversal rejection (`safe_artifact_path`).
   - Versioned `architecture_fingerprint_version` (`arch-fp-v2`) distinguishing incompatible legacy versions (`UNSUPPORTED_FINGERPRINT_VERSION` / `UNSUPPORTED_LEGACY_FORMAT`) from true architectural mismatches (`ARCHITECTURE_MISMATCH`).
3. **Architectural identity, precision & randomness**:
   - `mode="complete"` validates reconstructability & `architecture_fingerprint` (including shared parameters) BEFORE publishing files, while preserving Python/NumPy/PyTorch RNG states.
   - `load_neural_model` enforces explicit `dtype_policy` (`"strict"`, `"restore"`, `"cast"`) with zero silent precision loss and zero partial mutation on failure.
   - `mode="weights_only"` omits `config.json` and requires the caller to pass an instantiated module on load.

## Verification
```bash
pytest -v tests/test_persistence.py tests/test_production_readiness.py
```
