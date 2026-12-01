# Interoperability & Integration Guide

`LambdaModels` is an independent, consumer-neutral scientific modelling library. It does **not** assume or require any specific training framework, orchestration platform, or experiment manager.

Any external Python application—including native PyTorch scripts, scikit-learn pipelines, SciPy/POT scientific workflows, custom training engines, or GUI model builders—can integrate directly with `LambdaModels` through the contracts below.

---

## 1. Native PyTorch Interoperability

All LambdaModels neural architectures inherit from `torch.nn.Module` (via `lambdamodels.models.NeuralModel`) and preserve standard PyTorch semantics:

- `forward(...)`, `parameters()`, `named_parameters()`, `state_dict()`, `load_state_dict()`, `to(device, dtype)`, autograd, forward/backward hooks, and standard `torch.optim` optimizers work identically to native PyTorch modules.
- Consumers should type-hint against `lambdamodels.core.NativeNeuralModuleProtocol` when only standard `torch.nn.Module` behavior is required, and `NeuralModelProtocol` only when convenience methods (`predict`, `freeze`, `parameter_groups`) are needed.
- Standalone utilities in `lambdamodels.models.utils` (re-exported lazily from `lambdamodels.models`) operate on **any** native `torch.nn.Module` (including `torch.nn.Sequential` and third-party modules):
  - `predict_module(module, *args, **kwargs)` — runs under `torch.inference_mode()` while preserving mixed submodule train/eval modes and invoking forward hooks.
  - `freeze_parameters(module, selector)` / `unfreeze_parameters(module, selector)` — selective freezing by submodule name or glob pattern without altering `training` flags.
  - `select_parameter_groups(module, groups)` — disjoint parameter group construction (rejects overlapping or tied-parameter collisions).
  - `parameter_summary(module)` / `count_parameters(module)` — deduplicates tied parameters by default.
  - `architecture_fingerprint(module)` — deterministic SHA-256 fingerprint of module tree, non-parametric operations, and tensor shapes/dtypes.

---

## 2. Scikit-Learn & Classical Estimator Interoperability

Classical estimators (`lambdamodels.models.classical.ClassicalEstimator`, `SklearnEstimator`) follow native scikit-learn conventions:

- Compatible with `sklearn.base.clone`, `is_classifier`, `is_regressor`, `check_is_fitted`, `Pipeline`, and `GridSearchCV`.
- `predict_proba` is exposed **only** when supported by both the algorithm and configuration (e.g., `SVC(probability=True)` exposes `predict_proba`; `SVC(probability=False)` and regressors do not).
- Consumers should type-hint against `ClassifierProtocol` (fit + predict) or `ProbabilisticClassifierProtocol` (adds `predict_proba`).
- Resource bounds (`seed`, `threads`) are explicit first-class parameters; hidden `random_state`/`n_jobs` overrides in `parameters` are rejected.

---

## 3. Declarative Discovery, Schemas & Validation (Backend-Independent)

External tools (CLIs, config validators, GUIs, training engines) can inspect and validate the entire catalogue without importing `torch`, `sklearn`, `scipy`, or `ot`:

- `default_catalog().list(...)` / `describe(id)` — metadata, capabilities (`CapabilityProfile`), optional dependencies, and honest `serializable` flags.
- `default_catalog().schema(id)` — authoritative Draft 2020-12 JSON Schema loaded from `builtin_schemas.json`.
- `default_catalog().validate(spec)` — full JSON Schema (via `jsonschema.Draft202012Validator`) + static semantic validation (bounds, divisibility, nested activation/normalization kwargs, classical backend parameters, recursive component fields).
- `default_catalog().build(spec)` / `build_from_config(spec)` — validates, recursively resolves declared `component_fields`, and constructs the component.

---

## 4. Learned-State Transfer & Safe Persistence

- **Partial weight transfer**: `lambdamodels.persistence.transfer_weights(source, target, include=..., target_include=..., exclude=..., remap=..., strict_shapes=True, strict_missing=False, dry_run=False)` validates selectors, remapped destination coverage, shapes, dtypes, and shared-storage conflicts atomically before copying, and rolls back on unexpected copy errors.
- **Neural persistence**: `save_neural_model` / `load_neural_model` write atomic `lambdamodels-artifact-v3` directories with SHA-256 + byte-size verification for every file, `safetensors` shared-tensor deduplication, `tensor_dtypes`, and versioned `architecture_fingerprint` (`arch-fp-v2`) checks.
  - **Randomness neutrality**: Both `save_neural_model` (pre-publish reconstructability check) and `load_neural_model` (automatic reconstruction) preserve and restore Python, NumPy, PyTorch CPU, and (when already initialized) CUDA RNG states—even on failure—without initializing CUDA.
  - **Explicit numerical precision (`dtype_policy`)**: Automatic reconstruction (`model=None`) defaults to `dtype_policy="restore"` (exact `float64`/`bfloat16`/mixed dtype preservation). Loading into an existing `model` defaults to `dtype_policy="strict"` (raises `DTYPE_MISMATCH` without mutating `model`); callers may pass `dtype_policy="restore"` or `dtype_policy="cast"` explicitly.
  - `mode="complete"` verifies reconstructability and architectural identity (including shared parameters) **before** publishing any files to disk, rejecting stale/mutated configs (`STALE_CONFIGURATION` / `ARCHITECTURE_MISMATCH`).
  - `mode="weights_only"` omits `config.json` and requires the caller to pass an instantiated `torch.nn.Module` on load.
- **Classical persistence**: `save_classical_model` / `inspect_classical_artifact` / `load_classical_model` use `skops` with explicit caller-approved `trusted_types` (never raw `pickle`).
- **JSON-stateful components**: `save_stateful_component` / `load_stateful_component` persist JSON-safe `state_dict()` payloads with full manifest verification.

---

## 5. Structured Transformations & Reproducible Randomness

`lambdamodels.transforms` provides composable tensor, coordinate, and graph transforms (`GraphData`, `MaskDomain`, `TransformResult`, `ComposeTransforms`, `RandomApply`, `RandomChoice`):

- `GraphData` validates `edge_index` bounds/dtypes and requires every mask in `masks` to declare an explicit `MaskDomain` (`NODE`, `EDGE`, or `GRAPH`) in `mask_domains` (never inferred from mask names or lengths).
- Structural graph transforms (`GraphNodeDrop`, `GraphEdgeDrop`) align current `GraphData.masks` by their declared `MaskDomain` and maintain composed `node_current_to_original`, `node_original_to_current`, `edge_current_to_original`, and `edge_original_to_current` correspondence maps across arbitrary pipelines, alongside per-step `history_masks`.
- Per-instance `np.random.Generator` streams and per-call `seed` / `generator` (`np.random.Generator` or `torch.Generator`) overrides never mutate global NumPy or PyTorch RNG state.
