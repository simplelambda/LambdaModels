"""Migration parity tests comparing LambdaModels against LambdaForge under identical state and inputs."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest

lambdaforge = pytest.importorskip("lambdaforge")
torch = pytest.importorskip("torch")


@pytest.mark.parity
def test_mlp_and_entmax15_numerical_parity() -> None:
    from lambdaforge.nn import MLP as ForgeMLP
    from lambdaforge.nn import Entmax15 as ForgeEntmax15

    from lambdamodels.activations import Entmax15
    from lambdamodels.models import MLP

    torch.manual_seed(0)
    x = torch.randn(5, 8)
    assert torch.allclose(Entmax15()(x), ForgeEntmax15()(x), atol=1e-7)

    fm = ForgeMLP(8, 3, hidden=[16, 12], activation="gelu", normalization="layernorm", dropout=0.0, residual=True).eval()
    lm_model = MLP(8, 3, hidden=[16, 12], activation="gelu", normalization="layer_norm", dropout=0.0, residual=True).eval()
    lm_model.load_state_dict(fm.state_dict())
    assert torch.allclose(lm_model(x), fm(x), atol=1e-6)


@pytest.mark.parity
def test_neural_architectures_numerical_parity() -> None:
    from lambdaforge.nn import (
        EGNN as ForgeEGNN,
        GATv2 as ForgeGATv2,
        GCN as ForgeGCN,
        NODE as ForgeNODE,
        SIREN as ForgeSIREN,
        DeepSets as ForgeDeepSets,
        ResidualMLP as ForgeResidualMLP,
        ResNet2D as ForgeResNet2D,
        TemporalConvNet as ForgeTCN,
    )

    from lambdamodels.models import (
        EGNN,
        GATv2,
        GCN,
        NODE,
        SIREN,
        DeepSets,
        ResidualMLP,
        ResNet2D,
        TemporalConvNet,
    )

    torch.manual_seed(42)

    # ResidualMLP
    x = torch.randn(4, 8)
    f_rmlp = ForgeResidualMLP(8, 3, hidden_features=16, num_blocks=2, dropout=0.0).eval()
    l_rmlp = ResidualMLP(8, 3, hidden_features=16, num_blocks=2, dropout=0.0).eval()
    l_rmlp.load_state_dict(f_rmlp.state_dict())
    assert torch.allclose(l_rmlp(x), f_rmlp(x), atol=1e-6)

    # GCN & GATv2
    gx = torch.randn(6, 8)
    ei = torch.tensor([[0, 1, 2, 3, 4, 5], [1, 2, 0, 4, 5, 3]], dtype=torch.long)
    for f_cls, l_cls, kw in [
        (ForgeGCN, GCN, {"hidden_channels": [16], "dropout": 0.0}),
        (ForgeGATv2, GATv2, {"hidden_channels": [16], "heads": 2, "feature_dropout": 0.0}),
    ]:
        fm = f_cls(8, 4, **kw).eval()
        lm_m = l_cls(8, 4, **kw).eval()
        lm_m.load_state_dict(fm.state_dict())
        assert torch.allclose(lm_m(gx, ei), fm(gx, ei), atol=1e-6)

    # EGNN
    pos = torch.randn(6, 3)
    f_eg = ForgeEGNN(8, 4, hidden_channels=[16]).eval()
    l_eg = EGNN(8, 4, hidden_channels=[16]).eval()
    l_eg.load_state_dict(f_eg.state_dict())
    assert torch.allclose(l_eg(gx, ei, pos), f_eg(gx, ei, pos), atol=1e-6)

    # ResNet2D
    img = torch.randn(2, 3, 16, 16)
    f_rn = ForgeResNet2D(3, out_features=4, stage_channels=(8, 16), blocks_per_stage=(1, 1), stage_strides=(1, 2)).eval()
    l_rn = ResNet2D(3, out_features=4, stage_channels=(8, 16), blocks_per_stage=(1, 1), stage_strides=(1, 2)).eval()
    l_rn.load_state_dict(f_rn.state_dict())
    assert torch.allclose(l_rn(img), f_rn(img), atol=1e-6)

    # TemporalConvNet
    seq = torch.randn(2, 6, 8)
    f_tcn = ForgeTCN(8, [16, 16], out_features=4, dropout=0.0).eval()
    l_tcn = TemporalConvNet(8, [16, 16], out_features=4, dropout=0.0).eval()
    l_tcn.load_state_dict(f_tcn.state_dict())
    assert torch.allclose(l_tcn(seq), f_tcn(seq), atol=1e-6)

    # DeepSets, NODE, SIREN
    pts = torch.randn(2, 5, 8)
    f_ds, l_ds = ForgeDeepSets(8, 4, embedding_dim=16, encoder_hidden=(16,), decoder_hidden=(16,)).eval(), DeepSets(8, 4, embedding_dim=16, encoder_hidden=(16,), decoder_hidden=(16,)).eval()
    l_ds.load_state_dict(f_ds.state_dict())
    assert torch.allclose(l_ds(pts), f_ds(pts), atol=1e-6)

    f_node, l_node = ForgeNODE(8, 3, num_trees=4, depth=3).eval(), NODE(8, 3, num_trees=4, depth=3).eval()
    l_node.load_state_dict(f_node.state_dict())
    assert torch.allclose(l_node(x), f_node(x), atol=1e-6)

    f_sir, l_sir = ForgeSIREN(8, 3, hidden=2, hidden_features=16).eval(), SIREN(8, 3, hidden=2, hidden_features=16).eval()
    l_sir.load_state_dict(f_sir.state_dict())
    assert torch.allclose(l_sir(x), f_sir(x), atol=1e-6)


@pytest.mark.parity
def test_non_neural_scientific_parity() -> None:
    from lambdaforge.clustering import KMeans as ForgeKMeans
    from lambdaforge.data.CategoricalFeatureEncoder import CategoricalFeatureEncoder as ForgeCatEnc
    from lambdaforge.etl.TrainStandardizer import TrainStandardizer as ForgeTrainStd
    from lambdaforge.stats import EmpiricalNullCalibrator as ForgeEmpNull
    from lambdaforge.topology import SuperlevelMergeTree as ForgeSMT

    from lambdamodels.clustering import KMeans
    from lambdamodels.preprocessing import CategoricalFeatureEncoder, TrainStandardizer
    from lambdamodels.topology import SuperlevelMergeTree
    from lambdamodels.uncertainty import EmpiricalNullCalibrator

    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 0.2, (12, 3)), rng.normal(4, 0.2, (12, 3))])
    assert np.array_equal(KMeans(2, seed=0).cluster(X).labels, ForgeKMeans(2, seed=0).cluster(X).labels)

    vals = np.array([1.0, 3.0, 2.0, 4.0, 0.5])
    edges = np.array([[0, 1], [1, 2], [2, 3], [3, 4]])
    t1 = SuperlevelMergeTree().fit(vals, edges)
    t2 = ForgeSMT().fit(vals, edges)
    assert len(t1.branches) == len(t2.branches) and len(t1.events) == len(t2.events)

    ref = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    assert EmpiricalNullCalibrator().fit(ref).evaluate(0.45).p_value == ForgeEmpNull().fit(ref).evaluate(0.45).p_value

    rows = [["a", "x"], ["b", None], ["a", "y"]]
    assert torch.equal(
        CategoricalFeatureEncoder(return_tensors="pt").fit_transform(rows),
        ForgeCatEnc().fit_transform(rows),
    )

    ids = [f"id-{i}" for i in range(10)]
    splits = ["train"] * 10
    assert np.allclose(
        TrainStandardizer().fit(X[:10], ids=ids, splits=splits).transform(X[10:]),
        ForgeTrainStd().fit(X[:10], ids=ids, splits=splits).transform(X[10:]),
    )


@pytest.mark.parity
def test_lambdaforge_repository_unchanged() -> None:
    import os

    env_path = os.environ.get("LAMBDAFORGE_REPO")
    forge_root = (
        Path(env_path)
        if env_path
        else Path(__file__).resolve().parents[2] / "LambdaForge"
    )
    if not forge_root.exists():
        pytest.skip("Sibling LambdaForge checkout not present (set LAMBDAFORGE_REPO to enable).")
    proc = subprocess.run(
        ["git", "-C", str(forge_root), "status", "--short"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "", f"LambdaForge must remain untouched: {proc.stdout}"
