"""Tests for reusable PyTorch activations, normalizations, pooling, encodings, distances, kernels, similarities, and conformance."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

import lambdamodels as lm
from lambdamodels.activations import Entmax15, Entmoid15
from lambdamodels.conformance import (
    ArchitectureConformanceCase,
    ArchitectureConformancePack,
)
from lambdamodels.encodings import (
    FourierFeatureEncoding,
    LearnedPositionalEncoding,
    RotaryPositionalEncoding,
    SinusoidalPositionalEncoding,
)
from lambdamodels.normalizations import RMSNorm
from lambdamodels.pooling import (
    AttentionPooling,
    GatedAttentionPooling,
    MaxPooling,
    MeanPooling,
    SparseAttentionPooling,
    SparseMaxPooling,
    SparseMeanPooling,
    SparseSumPooling,
    TopKMeanPooling,
)
from lambdamodels.regularization import DropPath, FeatureDropout, GaussianNoise
from lambdamodels.registry import ComponentFactory


def test_all_catalog_activations_forward_and_gradients() -> None:
    cat = lm.default_catalog()
    for desc in cat.list(category="activation"):
        mod = cat.build(desc.id)
        x = torch.randn(3, 8, requires_grad=True)
        y = mod(x)
        expected_cols = 4 if desc.id in {"activation.glu", "activation.reglu", "activation.geglu", "activation.swiglu"} else 8
        assert y.shape == (3, expected_cols), desc.id
        y.sum().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all(), desc.id


def test_entmax15_and_entmoid15_autograd_gradcheck() -> None:
    x = torch.randn(2, 5, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(Entmax15(dim=-1), (x,), eps=1e-6, atol=1e-4)
    z = torch.randn(2, 5, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(Entmoid15(), (z,), eps=1e-6, atol=1e-4)


def test_rmsnorm_pytorch23_compatibility_and_formula() -> None:
    """Regression test: RMSNorm must work on PyTorch 2.3+ and match exact RMS formula & state_dict key."""
    norm = RMSNorm(6, eps=1e-6)
    assert "norm.weight" in norm.state_dict()
    x = torch.randn(3, 6, requires_grad=True)
    y = norm(x)
    expected = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * norm.state_dict()["norm.weight"]
    assert torch.allclose(y, expected, atol=1e-6)
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_all_catalog_normalizations() -> None:
    cat = lm.default_catalog()
    for desc in cat.list(category="normalization"):
        mod = ComponentFactory(desc.id, "normalization").build(features=32)
        inp = (
            torch.randn(2, 32, 4, requires_grad=True)
            if desc.id in {"normalization.instance_norm", "normalization.channel_layer_norm"}
            else torch.randn(2, 32, requires_grad=True)
        )
        out = mod(inp)
        assert out.shape == inp.shape, desc.id
        out.sum().backward()
        assert inp.grad is not None and torch.isfinite(inp.grad).all(), desc.id


def test_dense_and_sparse_pooling_mask_and_batch_semantics() -> None:
    x = torch.randn(2, 5, 8, requires_grad=True)
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 0]], dtype=torch.bool)
    for pool in [
        MeanPooling(),
        MaxPooling(),
        TopKMeanPooling(k=2),
        AttentionPooling(in_features=8),
        GatedAttentionPooling(in_features=8),
    ]:
        out = pool(x, mask=mask)
        assert out.shape == (2, 8)
        assert torch.isfinite(out).all()

    nodes = torch.randn(7, 8)
    batch = torch.tensor([0, 0, 0, 1, 1, 2, 2], dtype=torch.long)
    for sp in [
        SparseMeanPooling(),
        SparseSumPooling(),
        SparseMaxPooling(),
        SparseAttentionPooling(in_features=8),
    ]:
        out = sp(nodes, batch)
        assert out.shape == (3, 8)
        assert torch.isfinite(out).all()


def test_encodings_and_regularization() -> None:
    seq = torch.randn(2, 6, 16)
    assert SinusoidalPositionalEncoding(16)(seq).shape == (2, 6, 16)
    assert LearnedPositionalEncoding(16, max_length=16)(seq).shape == (2, 6, 16)
    assert RotaryPositionalEncoding(16)(seq).shape == (2, 6, 16)
    assert FourierFeatureEncoding(4, num_frequencies=8)(torch.randn(2, 4)).shape == (2, 16)

    for reg in [DropPath(0.2), FeatureDropout(0.2), GaussianNoise(0.1)]:
        reg.train()
        assert reg(seq).shape == seq.shape
        reg.eval()
        assert torch.allclose(reg(seq), seq)


def test_distances_kernels_similarities_and_conformance() -> None:
    cat = lm.default_catalog()
    a = torch.randn(2, 4, 8)
    b = torch.randn(2, 5, 8)
    for desc in cat.list(category="distance"):
        mod = cat.build(desc.id, num_features=8) if desc.id == "distance.mahalanobis" else cat.build(desc.id)
        d = mod(a, b)
        assert d.shape == (2, 4, 5) and torch.isfinite(d).all()
        d_self = mod(a, a)
        assert torch.allclose(torch.diagonal(d_self, dim1=-2, dim2=-1), torch.zeros(2, 4), atol=1e-3)

    for desc in cat.list(category="kernel"):
        k = cat.build(desc.id)(a, b)
        assert k.shape == (2, 4, 5) and torch.isfinite(k).all()

    for desc in cat.list(category="similarity"):
        mod = cat.build(desc.id, in_features=8) if desc.id == "similarity.bilinear" else cat.build(desc.id)
        s = mod(a, b)
        assert s.shape == (2, 4, 5) and torch.isfinite(s).all()

    torch.manual_seed(0)
    ref_model = lm.models.MLP(8, 3, hidden=[16]).eval()
    ref_input = torch.randn(4, 8)
    with torch.no_grad():
        ref_output = ref_model(ref_input)
    pack = ArchitectureConformancePack(
        name="mlp-smoke",
        cases=(
            ArchitectureConformanceCase(
                name="mlp-forward",
                model_factory=lambda: lm.models.MLP(8, 3, hidden=[16]),
                inputs=(ref_input,),
                expected_output=ref_output,
                expected_state=ref_model.state_dict(),
                source="unit-test",
                expected_parameter_count=ref_model.num_parameters(),
            ),
        ),
    )
    results = pack.run()
    assert len(results) == 1 and results[0]["passed"] is True
