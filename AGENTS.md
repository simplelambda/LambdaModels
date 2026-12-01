# LambdaModels Contributor & Agent Guide

## Scope & Responsibility Boundaries

- **Belongs in LambdaModels**: Neural architectures (`torch.nn.Module`), reusable neural operators (activations, normalizations, pooling, encodings, regularization, layers), classical estimators, clustering, preprocessing, distances, kernels, similarities, optimal transport (FGW), topology, uncertainty/calibration, structured transforms, conformance utilities, component catalog, unified configuration, and safe persistence.
- **Must NOT enter LambdaModels**: Work/Execution/Run/Attempt/Job/Study orchestration, HPO/sweeps, cluster/SSH/SLURM management, dataset registries/transfers, neural training loops/callbacks/Lightning, general training losses/metrics, or UIs.
- **Zero upstream coupling**: Production code under `src/lambdamodels/` must never import `lambdaforge` or `lambdatrain`.

## Architectural Rules

1. **Lazy imports & optional backends**: Never import `torch`, `sklearn`, `scipy`, `ot`, `xgboost`, `lightgbm`, `catboost`, `safetensors`, or `skops` at package top level or during catalog listing/description/schema/validation.
2. **Protocols over monolithic inheritance**: Use `lambdamodels.core.contracts` protocols (`NativeNeuralModuleProtocol`, `ClassifierProtocol`, `ProbabilisticClassifierProtocol`, etc.) and explicit `CapabilityProfile` metadata; never add dummy `predict_proba` or `transform` methods for unsupported operations.
3. **One canonical config path**: Typed dataclasses, declarative YAML/JSON, and direct Python constructors must share strict JSON Schema (`Draft202012Validator`) + static semantic validation. Never use `eval` or unrestricted dynamic imports from config.
4. **Independent module state**: Configurable layers must receive independent instances by default; parameter sharing must be explicit.
5. **Safe persistence & architectural identity**: Always separate config from learned state with SHA-256 + byte-size manifests and `architecture_fingerprint` verification. Never use unrestricted `pickle` deserialization as a default.

## Task-to-Skill Routing Table

Before implementing or reviewing a component, read the corresponding repository-local skill under `.agents/skills/`:

| Task | Skill |
| :--- | :--- |
| Add a PyTorch neural architecture | `.agents/skills/create-neural-model/SKILL.md` |
| Add a classical / boosting estimator | `.agents/skills/create-classical-estimator/SKILL.md` |
| Add a clustering algorithm | `.agents/skills/create-clustering-algorithm/SKILL.md` |
| Add a distance, kernel, or similarity operator | `.agents/skills/create-distance-operator/SKILL.md` |
| Add an activation module | `.agents/skills/create-activation/SKILL.md` |
| Add a normalization layer | `.agents/skills/create-normalization/SKILL.md` |
| Add a dense or sparse pooling operator | `.agents/skills/create-pooling/SKILL.md` |
| Add a masking, geometric, or graph transform | `.agents/skills/create-transformation/SKILL.md` |
| Add a preprocessing transformer | `.agents/skills/create-preprocessor/SKILL.md` |
| Register a component & sync schemas | `.agents/skills/register-component/SKILL.md` |
| Implement or audit safe serialization | `.agents/skills/implement-serialization/SKILL.md` |
| Verify mathematical & scientific conformance | `.agents/skills/scientific-conformance/SKILL.md` |
| Review a component before merge | `.agents/skills/review-component/SKILL.md` |

## Verification Checklist

Run the same verification commands enforced in `.github/workflows/ci.yml`:

```bash
PYTHONPATH=src python tools/generate_builtin_schemas.py --check --ignore-backend-drift
ruff check --ignore E501 src/lambdamodels/core src/lambdamodels/config src/lambdamodels/registry src/lambdamodels/persistence src/lambdamodels/preprocessing src/lambdamodels/models/classical src/lambdamodels/models/dense src/lambdamodels/models/base.py src/lambdamodels/models/heads.py src/lambdamodels/models/utils.py src/lambdamodels/transforms examples tests/test_production_readiness.py tests/test_agent_skills.py
mypy -p lambdamodels.core -p lambdamodels.config -p lambdamodels.registry -p lambdamodels.persistence -p lambdamodels.preprocessing -p lambdamodels.models.classical -p lambdamodels.models.dense -m lambdamodels.models.base -m lambdamodels.models.heads -m lambdamodels.models.utils
pytest -v
python -m build --wheel --sdist
```
