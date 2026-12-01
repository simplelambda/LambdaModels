"""Tests for unified configuration, schema generation, codecs, and component catalog."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass

import pytest

import lambdamodels as lm
from lambdamodels.config import (
    CodecRegistry,
    ComponentSpec,
    ConfigCodec,
    HiddenLayerConfig,
    MLPConfig,
    build_from_config,
    dump_config,
    parse_config,
)
from lambdamodels.core import (
    BackendKind,
    CapabilityProfile,
    ConfigurationError,
    LearningMechanism,
    ModelFamily,
    UnknownComponentError,
)
from lambdamodels.registry import ComponentCatalog, ComponentDescriptor, ComponentFactory


def test_catalog_listing_does_not_import_heavy_backends() -> None:
    """Listing, filtering, describing, and schema-inspecting must not import torch or sklearn."""
    code = (
        "import sys, lambdamodels as lm\n"
        "cat = lm.default_catalog()\n"
        "all_items = cat.list()\n"
        "assert len(all_items) >= 150\n"
        "assert len(cat.list(category='model', backend='pytorch')) >= 55\n"
        "assert len(cat.list(category='model', backend='scikit-learn')) >= 14\n"
        "assert cat.describe('mlp').id == 'neural.mlp'\n"
        "schema = cat.schema('neural.mlp')\n"
        "assert 'hidden_layers' in schema['properties']\n"
        "assert 'torch' not in sys.modules\n"
        "assert 'sklearn' not in sys.modules\n"
    )
    env = dict(**__import__("os").environ, PYTHONPATH="src")
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0, proc.stderr


def test_catalog_unknown_and_duplicate_errors() -> None:
    cat = ComponentCatalog()
    with pytest.raises(UnknownComponentError):
        cat.describe("does.not.exist")

    desc = ComponentDescriptor(
        id="custom.dummy",
        name="Dummy",
        description="Test component.",
        category="model",
        family=ModelFamily.DENSE,
        backend=BackendKind.PYTHON,
        learning_mechanism=LearningMechanism.STATELESS,
        target=lambda x=1: x,
    )
    cat.register(desc)
    assert cat.build("custom.dummy", {"x": 42}) == 42

    with pytest.raises(ConfigurationError):
        cat.register(desc)
    cat.register(desc, replace=True)


def test_mlp_config_shorthand_and_per_layer_roundtrip() -> None:
    yaml_text = """
type: neural.mlp
in_features: 32
out_features: 2
hidden_layers:
  - units: 256
    activation: gelu
    normalization: layer_norm
    dropout: 0.1
  - units: 128
    activation:
      type: leaky_relu
      negative_slope: 0.2
    normalization: rms_norm
    dropout: 0.2
  - units: 64
    activation: relu
    normalization: identity
    dropout: 0.0
"""
    spec = parse_config(yaml_text)
    assert spec.type == "neural.mlp"
    cfg = MLPConfig.from_dict(spec.params)
    assert len(cfg.resolved_layers) == 3
    assert cfg.resolved_layers[1].activation == "leaky_relu"
    assert cfg.resolved_layers[1].activation_kwargs == {"negative_slope": 0.2}

    dumped = dump_config(cfg.to_dict(), format="yaml")
    reparsed = MLPConfig.from_dict(parse_config(dumped).params)
    assert reparsed.to_dict() == cfg.to_dict()

    # Shorthand form
    short = MLPConfig(in_features=16, out_features=4, hidden=[32, 16], activation="silu", dropout=0.1)
    assert [layer.units for layer in short.resolved_layers] == [32, 16]
    assert all(layer.activation == "silu" for layer in short.resolved_layers)

    # Mutually exclusive options rejected
    with pytest.raises(ConfigurationError):
        MLPConfig(
            in_features=16,
            out_features=4,
            hidden=[32],
            hidden_layers=(HiddenLayerConfig(units=32),),
        )


def test_config_codecs_reject_unregistered_and_roundtrip_registered() -> None:
    @dataclass
    class CustomSchedule:
        steps: int
        beta: float

    reg = CodecRegistry()
    with pytest.raises(ConfigurationError):
        reg.encode(CustomSchedule(10, 0.5))

    reg.register(
        ConfigCodec(
            tag="custom.schedule",
            python_type=CustomSchedule,
            encode=lambda s: {"steps": s.steps, "beta": s.beta},
            decode=lambda d: CustomSchedule(d["steps"], d["beta"]),
        )
    )
    encoded = reg.encode(CustomSchedule(10, 0.5))
    assert encoded["$codec"] == "custom.schedule"
    decoded = reg.decode(encoded)
    assert decoded == CustomSchedule(10, 0.5)

    with pytest.raises(ConfigurationError):
        reg.decode({"$codec": "evil.eval", "data": {}})


def test_component_factory_creates_independent_state() -> None:
    torch = pytest.importorskip("torch")
    factory = ComponentFactory("layer_norm", "normalization", {"eps": 1e-6})
    n1 = factory.build(features=8)
    n2 = factory.build(features=8)
    assert n1 is not n2
    assert list(n1.parameters())[0] is not list(n2.parameters())[0]
    assert torch.allclose(n1(torch.ones(2, 8)), n2(torch.ones(2, 8)))

    with pytest.raises(lm.ContractError):
        ComponentFactory("layer_norm", "normalization", {"normalized_shape": 8})


def test_mlp_yaml_build_and_independent_layer_state() -> None:
    torch = pytest.importorskip("torch")
    mlp = build_from_config(
        {
            "type": "neural.mlp",
            "in_features": 12,
            "out_features": 3,
            "hidden_layers": [
                {"units": 16, "activation": "prelu", "normalization": "layer_norm", "dropout": 0.1},
                {"units": 16, "activation": "prelu", "normalization": "rms_norm", "dropout": 0.0},
            ],
            "residual": True,
        }
    )
    assert mlp.activations[0] is not mlp.activations[1]
    assert list(mlp.activations[0].parameters())[0] is not list(mlp.activations[1].parameters())[0]
    x = torch.randn(4, 12, requires_grad=True)
    y = mlp(x)
    assert y.shape == (4, 3)
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
