---
name: review-component
description: Perform a thorough architectural, scientific, security, and maintainability review of a LambdaModels component before merge.
---

# Skill: Review a Component

## When to Use
Use this skill when reviewing a new or refactored component in `src/lambdamodels/`.

## Review Checklist
1. **Scope Boundary**: Does it belong in `LambdaModels`? Reject training loops, general losses, HPO, cluster orchestration, or any `lambdaforge`/`lambdatrain` imports.
2. **Lazy Imports**: Does importing `lambdamodels` or calling `default_catalog().list()` / `schema()` / `validate()` avoid importing `torch`, `sklearn`, `scipy`, `ot`, `safetensors`, or `skops`?
3. **Configuration & Schema Drift**: Does `builtin_schemas.json` match the constructor signature with zero drift? Are there any silent `**kwargs` that bypass validation?
4. **Protocols & Capabilities**: Are `CapabilityProfile`, `serializable`, and protocol implementations (`NativeNeuralModuleProtocol`, `ClassifierProtocol`, `ProbabilisticClassifierProtocol`) honest—with zero dummy methods?
5. **Independent State & Persistence**: Are layer instances independent? Does `architecture_fingerprint` detect mutations? Is persistence free of raw `pickle`?
6. **Code Quality**:
   ```bash
   ruff check src tests examples
   mypy src/lambdamodels
   pytest -v
   ```
