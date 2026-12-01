# LambdaModels

[Español](README.es.md) · English

**LambdaModels** is an independent scientific modelling library in the SimpleLambda ecosystem. It provides reusable neural network architectures, classical machine learning estimators, clustering algorithms, preprocessing transformers, distances, kernels, similarities, Fused Gromov-Wasserstein optimal transport, topological merge trees, and uncertainty calibration — all backed by a lightweight, metadata-only component catalogue and unified typed/declarative configuration.

LambdaModels is designed to operate completely independently of `LambdaForge` (research infrastructure/orchestration) and `LambdaTrain` (training loops, general losses, and trainer lifecycle).

## Design Principles

- **Native backend interoperability**: PyTorch architectures are native `torch.nn.Module` subclasses (`NeuralModel`) compatible with standard PyTorch optimizers, autograd, hooks, and `state_dict`. Classical estimators wrap mature `scikit-learn` (and optional `XGBoost`/`LightGBM`/`CatBoost`) backends without requiring PyTorch.
- **Optional dependencies & lazy imports**: A lightweight installation (`numpy`, `PyYAML`, `jsonschema`) supports catalogue discovery, schema inspection, strict Draft 2020-12 configuration validation, topology, empirical null calibration, `TrainStandardizer`, and `CategoricalFeatureEncoder` without importing PyTorch or scikit-learn.
- **One canonical configuration path**: Direct Python construction, typed dataclasses (`MLPConfig`, `HiddenLayerConfig`, `ComponentSpec`), and declarative YAML/JSON share one validation and construction mechanism.
- **Safe persistence**: Separates JSON configuration and SHA-256 manifests from learned state (`safetensors` / `weights_only=True` for PyTorch, `skops` with explicit trust approval for classical estimators, canonical JSON for stateful math components). Never defaults to unrestricted `pickle`.

## Installation

```bash
# Lightweight core (catalog, config, topology, empirical null, numpy preprocessing)
pip install lambdamodels

# Optional domain extras
pip install "lambdamodels[neural]"
pip install "lambdamodels[classical]"
pip install "lambdamodels[clustering]"
pip install "lambdamodels[optimal-transport]"
pip install "lambdamodels[boosting]"
pip install "lambdamodels[persistence]"
```

## Quick Start

### 1. Discover & Inspect Components (No Heavy Backend Imports)

```python
import lambdamodels as lm

catalog = lm.default_catalog()
print(len(catalog.list()))  # 194 registered components
print([d.id for d in catalog.list(category="model", backend="scikit-learn")])
schema = catalog.schema("neural.mlp")
```

### 2. Declarative YAML / Per-Layer Neural Construction

```python
import torch
import lambdamodels as lm

model = lm.build_from_config(
    """
    type: neural.mlp
    in_features: 32
    out_features: 2
    hidden_layers:
      - units: 256
        activation: gelu
        normalization: layer_norm
        dropout: 0.1
      - units: 128
        activation: silu
        normalization: rms_norm
        dropout: 0.2
      - units: 64
        activation: relu
        normalization: identity
        dropout: 0.0
    """
)
logits = model(torch.randn(8, 32))
```

### 3. Classical Estimators & Preprocessing (Without PyTorch)

```python
import numpy as np
import lambdamodels as lm
from lambdamodels.preprocessing import PreprocessingPipeline, SimpleImputer, StandardScaler

rng = np.random.default_rng(0)
X = rng.normal(size=(50, 6))
y = (X[:, 0] > 0).astype(int)

pipe = PreprocessingPipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
])
X_clean = pipe.fit_transform(X)

clf = lm.default_catalog().build("classical.random_forest_classifier", seed=0, n_estimators=50)
clf.fit(X_clean, y)
probs = clf.predict_proba(X_clean[:5])
```

## Documentation

- [Interoperability & Integration Guide](docs/INTEROPERABILITY.md)
- [Public API & Compatibility Policy](docs/PUBLIC_API_AND_COMPATIBILITY.md)
- [Architecture Decision Records & Defect Ledger](docs/ARCHITECTURE_AND_ADRS.md)
- [Migration Matrix from LambdaForge](docs/migration/MIGRATION_MATRIX.md)
