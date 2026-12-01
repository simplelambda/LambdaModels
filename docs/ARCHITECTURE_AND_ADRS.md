# LambdaModels Architecture Decision Records (ADRs) & Defect Resolution Ledger

## Architectural Decision Records

### ADR-001: Protocols & Four-Layer Effective Capabilities
- **Context**: A general scientific modelling library spans PyTorch `nn.Module`s, scikit-learn self-fitting estimators, non-differentiable clusterers, optimal transport solvers, and topological filtrations.
- **Decision**: Avoid a universal abstract base class with mandatory `fit`/`forward`/`predict`. Use runtime-checkable Python protocols (`lambdamodels.core.contracts`) and a four-layer capability model (`CapabilityProfile` + `EffectiveCapabilities`: intrinsic, config-dependent, state-dependent, environment-dependent) exposed via `describe_capabilities(instance)`.
- **Consequence**: Unsupported operations (such as `predict_proba` on regressors or `SVC(probability=False)`) are omitted via `_ConditionalMethod` descriptors rather than stubbed.

### ADR-002: Backend-Independent Metadata & Static Validation
- **Context**: `LambdaForge` Studio, HPO search-space authoring, and lightweight environments must inspect model metadata, schemas, and configuration validity without installing or importing PyTorch or scikit-learn.
- **Decision**: `ComponentCatalog` stores metadata-only `ComponentDescriptor` objects and performs static semantic validation (`lambdamodels.config.validators`) before resolving or importing targets.
- **Consequence**: Invalid dimensions, attention head mismatches, negative dropout, unknown activation aliases, and incompatible clustering/distance pairs fail fast with `ConfigurationError` without importing heavy backends.

### ADR-003: Explicit Recursive Declarative Composition
- **Context**: Composite models (`AutoEncoder`, `VariationalAutoEncoder`, `EnsembleModel`, `MixtureOfExperts`, `MultiTaskModel`, `SiameseModel`, `EncoderHeadModel`, etc.) previously required live Python objects.
- **Decision**: Each composite descriptor declares `component_fields`. `ComponentCatalog.build()` recursively resolves nested `ComponentSpec` values *only* within declared `component_fields` with a recursion depth cap, and attaches canonical `_lambdamodels_config` for full persistence round-trips.
- **Consequence**: Arbitrary dictionaries are never executed as code, and composite architectures round-trip cleanly through `save_neural_model` / `load_neural_model`.

### ADR-004: Artifact Format v2 — Full Integrity, Atomic Publication & Shared Tensors
- **Context**: Initial persistence hashed only the weights file, allowing silent `config.json` tampering, lacked path-traversal checks, and could fail under `safetensors` when models contained tied/shared weights.
- **Decision**: `lambdamodels-artifact-v2` records SHA-256 and byte-size for *every* tracked file (`config.json`, weights, state), distinguishes `complete_model` vs `weights_only`, publishes via atomic staging directory replacement, rejects path traversal, and deduplicates storage-aliased tensors with explicit `shared_tensors` alias restoration.
- **Consequence**: Corruption or tampering of either configuration or weights is detected before any file is loaded.

### ADR-005: Native PyTorch & Scikit-learn Interoperability
- **Decision**:
  - `NeuralModel.predict()` snapshots every submodule's `training` flag, invokes `self(*args, **kwargs)` (preserving forward hooks), and restores all submodule modes in `finally:`.
  - `ClassicalEstimator` stores `__init__` arguments verbatim, implements `_estimator_type`, `__sklearn_tags__`, `__sklearn_is_fitted__`, `classes_`, `score`, and conditional `predict_proba`, enabling native `sklearn.base.clone`, `is_classifier`/`is_regressor`, `check_is_fitted`, and `Pipeline`.

### ADR-006: Transfer Learning & Composition Primitives
- **Decision**: Provide architectural state-management primitives — selective `freeze(selector)` / `unfreeze(selector)`, `parameter_summary()`, overlap-checked `parameter_groups(...)`, atomic `transfer_weights(...)` with `WeightTransferReport`, and reusable `ClassificationHead`, `RegressionHead`, `ReconstructionHead`, `ProjectionHead`, `EncoderHeadModel` — without introducing training loops or schedulers.

---

## Defect Audit & Resolution Ledger (0.1.0 -> Consolidated)

| Defect | Original Behavior | Root Cause | Implemented Correction | Regression Test | Status |
|---|---|---|---|---|---|
| `predict()` hook bypass & mode clobbering | `NeuralModel.predict` called `self.forward()` directly and saved only top-level `self.training` | Direct `forward()` skipped PyTorch hooks; `self.train(was_training)` overwrote mixed submodule modes (e.g. frozen `encoder.eval()`) | Snapshot `{m: m.training for m in self.modules()}`, call `self(*args, **kwargs)`, restore all submodule modes in `finally` | `test_scenario_c_transfer_learning_selective_freeze_and_predict_modes` | Verified |
| Undetected `config.json` tampering | Editing `config.json` in a saved neural artifact silently loaded the altered architecture | `manifest.json` only tracked `state_sha256` for weights, not `config.json` | Upgraded to `lambdamodels-artifact-v2` tracking SHA-256 + byte size for all artifact files; verify all files before loading | `test_scenario_b_composite_persistence_integrity_and_shared_tensors` | Verified |
| Path traversal & partial writes | `manifest.state_file` not confined to artifact root; files written directly to destination | Missing path containment check and atomic staging directory | Added `safe_artifact_path` and `atomic_artifact_dir` | `test_scenario_b_composite_persistence_integrity_and_shared_tensors` | Verified |
| Shared/tied tensors under `safetensors` | `safetensors.torch.save_file` raises on shared memory tensors | Raw `state_dict` passed directly to `safetensors` | `_extract_state_and_aliases` deduplicates by `data_ptr()` and records `shared_tensors` restored on load | `test_scenario_b` (verified with `safetensors 0.8.0`) | Verified |
| `sklearn.base.clone` & `is_classifier` failure | `clone(est)` raised `RuntimeError`; `is_classifier(clf)` returned `False`; dummy `predict_proba` exposed on regressors | `__init__` mutated `parameters`; missing `_estimator_type`/`__sklearn_tags__`; unconditional `predict_proba` method | Verbatim `__init__` storage, `_estimator_type`, `__sklearn_tags__`, `__sklearn_is_fitted__`, `_ConditionalMethod` descriptor | `test_scenario_d_classical_sklearn_interop_without_torch` | Verified |
| Nested declarative composition failure | `build_from_config` failed on `neural.autoencoder` with nested `encoder`/`decoder` specs | `ComponentCatalog.build` did not recursively resolve declared `component_fields` | Explicit `component_fields` resolution + `_lambdamodels_config` capture | `test_scenario_b_composite_persistence_integrity_and_shared_tensors` | Verified |
| Static validation accepted invalid configs | `catalog.validate("neural.gcn", {"in_channels": -5})` succeeded | Validation relied only on `inspect.signature.bind` | Added backend-independent `validate_static_semantics` checking bounds, divisibility, aliases, and clustering/distance rules | `test_scenario_g_lightweight_catalogue_without_heavy_backends` | Verified |
| `RMSNorm` PyTorch 2.3 crash | `vars(nn)["RMSNorm"]` raised `KeyError` on PyTorch 2.3.x | `torch.nn.RMSNorm` added in PyTorch 2.4 | Pure-PyTorch `_FallbackRMSNorm` with identical `norm.weight` `state_dict` key | `test_rmsnorm_pytorch23_compatibility_and_formula` | Verified |
| Hardcoded developer path in parity tests | `test_parity_with_lambdaforge.py` hardcoded an absolute user home path | Absolute path literal | Resolved via `LAMBDAFORGE_REPO` env var or relative sibling path | `test_lambdaforge_repository_unchanged` | Verified |
