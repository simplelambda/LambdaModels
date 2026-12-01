# Public API & Compatibility Policy

## 1. Supported Public Entry Points

The following namespaces constitute the supported public API of `LambdaModels`:

- `lambdamodels` — version, `default_catalog`, `ComponentCatalog`, `ComponentDescriptor`, `ComponentSpec`, `build_from_config`, `load_config`, `validate_config`.
- `lambdamodels.core` — protocols (`Configurable`, `NativeNeuralModuleProtocol`, `NeuralModelProtocol`, `EstimatorProtocol`, `PredictorProtocol`, `ClassifierProtocol`, `ProbabilisticClassifierProtocol`, `RegressorProtocol`, `TransformerProtocol`, `ClustererProtocol`, `GenerativeProtocol`, `DistanceOperatorProtocol`, `KernelOperatorProtocol`, `SimilarityOperatorProtocol`), capability metadata (`CapabilityProfile`, `EffectiveCapabilities`, `BackendKind`, `ModelFamily`, `LearningMechanism`), and error hierarchy (`LambdaModelsError`, `ConfigurationError`, `ContractError`, `MissingDependencyError`, `PersistenceError`, `UnknownComponentError`).
- `lambdamodels.config` — `ComponentSpec`, `SubcomponentSpec`, `HiddenLayerConfig`, `MLPConfig`, `load_config`, `validate_config`, `build_from_config`, `schema_from_dataclass`, `schema_from_callable`.
- `lambdamodels.registry` — `ComponentCatalog`, `ComponentDescriptor`, `ScientificReference`, `default_catalog`, `build_component`.
- `lambdamodels.models` — `NeuralModel`, heads (`ClassificationHead`, `RegressionHead`, `ReconstructionHead`, `ProjectionHead`, `EncoderHeadModel`, `StructuredModel`), standalone native-module utilities (`architecture_fingerprint`, `count_parameters`, `freeze_parameters`, `unfreeze_parameters`, `parameter_summary`, `predict_module`, `select_parameters`, `select_parameter_groups`), neural model families, and `ClassicalEstimator` / `SklearnEstimator`.
- `lambdamodels.persistence` — `save_neural_model`, `load_neural_model`, `save_classical_model`, `inspect_classical_artifact`, `load_classical_model`, `save_stateful_component`, `load_stateful_component`, `transfer_weights`, `WeightTransferReport`, `ModelArtifactManifest`.
- `lambdamodels.activations`, `lambdamodels.normalizations`, `lambdamodels.pooling`, `lambdamodels.encodings`, `lambdamodels.regularization`, `lambdamodels.layers`, `lambdamodels.distances`, `lambdamodels.kernels`, `lambdamodels.similarities`, `lambdamodels.clustering`, `lambdamodels.optimal_transport`, `lambdamodels.preprocessing`, `lambdamodels.topology`, `lambdamodels.uncertainty`, `lambdamodels.transforms`, `lambdamodels.conformance`.

Internal helpers prefixed with `_` are private and may change without notice.

## 2. Schema & Artifact Versioning

- **Component schemas**: `builtin_schemas.json` carries `"schema_bundle_version": "lambdamodels-schemas-v1"` and per-component `x-lambdamodels-schema-version`. Adding optional parameters with defaults is backwards-compatible; removing or renaming required parameters bumps the component schema version.
  - **Reproducible generation**: Authoritative schemas are generated via `PYTHONPATH=src python tools/generate_builtin_schemas.py` in the reference environment (Python 3.10, PyTorch 2.3.x, scikit-learn 1.7.x) and checked in CI via `python tools/generate_builtin_schemas.py --check --ignore-backend-drift`. All 174 non-classical schemas are bit-for-bit identical across Python 3.10–3.11 and PyTorch 2.3–2.13; minor scikit-learn version differences (e.g., `LogisticRegression.multi_class` removed in scikit-learn 1.9, `SVC`/`GradientBoosting` defaults) are isolated to `classical.*` backend parameter introspection.
- **Saved artifacts**: `manifest.json` carries `"format_version": "lambdamodels-artifact-v3"` and `"architecture_fingerprint_version": "arch-fp-v2"`, together with `"tensor_dtypes"` for exact numerical precision restoration.
  - Artifacts using older or incompatible fingerprint versions (`lambdamodels-artifact-v2` without `arch-fp-v2`, or `lambdamodels-artifact-v1` under `strict=True`) are explicitly distinguished from architectural mismatches via `UNSUPPORTED_FINGERPRINT_VERSION` / `UNSUPPORTED_LEGACY_FORMAT`—integrity and architectural checks are never silently bypassed.

## 3. Optional Dependency Guarantees

- Importing `lambdamodels`, `lambdamodels.core`, `lambdamodels.config`, `lambdamodels.registry`, or calling `default_catalog().list()` / `describe()` / `schema()` / `validate()` must **never** import `torch`, `sklearn`, `scipy`, `ot`, `xgboost`, `lightgbm`, `catboost`, `safetensors`, or `skops`.
- Base runtime dependencies are limited to `numpy`, `PyYAML`, and `jsonschema`.

## 4. Versioning

`LambdaModels` follows Semantic Versioning (`0.y.z` during pre-1.0 stabilization; `MAJOR.MINOR.PATCH` from `1.0.0` onward).
