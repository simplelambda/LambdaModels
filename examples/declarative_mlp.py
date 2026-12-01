"""Example: Declarative YAML, typed MLPConfig, native PyTorch forward, and safe persistence."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import torch

import lambdamodels as lm
from lambdamodels.persistence import load_neural_model, save_neural_model

YAML_CONFIG = """
type: neural.mlp
in_features: 16
out_features: 3
hidden_layers:
  - units: 64
    activation: gelu
    normalization: layer_norm
    dropout: 0.1
  - units: 32
    activation: silu
    normalization: rms_norm
    dropout: 0.0
"""


def main() -> None:
    model = lm.build_from_config(YAML_CONFIG)
    x = torch.randn(4, 16)
    out = model.predict(x)
    print(f"Built MLP with {model.num_parameters()} parameters; output shape={tuple(out.shape)}")

    with TemporaryDirectory() as tmp:
        artifact = save_neural_model(model, Path(tmp) / "mlp")
        reloaded = load_neural_model(artifact)
        assert torch.allclose(reloaded.predict(x), out)
        print(f"Verified safe persistence round-trip at {artifact}")


if __name__ == "__main__":
    main()
