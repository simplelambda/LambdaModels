"""End-to-end integration acceptance scenarios (Scenarios A through H)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import lambdamodels as lm
from lambdamodels.core import (
    BackendKind,
    CapabilityProfile,
    ConfigurationError,
    ContractError,
    LearningMechanism,
    ModelFamily,
    PersistenceError,
    describe_capabilities,
)
from lambdamodels.registry import ComponentCatalog, ComponentDescriptor


def test_scenario_a_declarative_vs_python_mlp() -> None:
    torch = pytest.importorskip("torch")
    from lambdamodels.models import MLP

    py_mlp = MLP(
        in_features=16,
        out_features=3,
        hidden=[32, 16],
        activation="gelu",
        normalization="layer_norm",
        dropout=0.1,
    ).eval()
    yaml_mlp = lm.build_from_config(
        """
        type: neural.mlp
        in_features: 16
        out_features: 3
        hidden_layers:
          - units: 32
            activation: gelu
            normalization: layer_norm
            dropout: 0.1
          - units: 16
            activation: gelu
            normalization: layer_norm
            dropout: 0.1
        """
    ).eval()
    assert py_mlp.get_config() == yaml_mlp.get_config()
    yaml_mlp.load_state_dict(py_mlp.state_dict())
    x = torch.randn(4, 16)
    assert torch.allclose(py_mlp(x), yaml_mlp(x), atol=1e-6)


def test_scenario_b_composite_persistence_integrity_and_shared_tensors(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from lambdamodels.persistence import load_neural_model, save_neural_model

    ae = lm.build_from_config(
        """
        type: neural.autoencoder
        encoder:
          type: neural.mlp
          in_features: 16
          out_features: 4
          hidden: [12]
        decoder:
          type: neural.mlp
          in_features: 4
          out_features: 16
          hidden: [12]
        """
    )
    x = torch.randn(3, 16)
    expected = ae.predict(x)

    # Complete artifact round-trip
    out_dir = tmp_path / "ae_complete"
    save_neural_model(ae, out_dir)
    reloaded = load_neural_model(out_dir)
    assert torch.allclose(reloaded.predict(x), expected)

    # Config tampering MUST be detected
    cfg_path = out_dir / "config.json"
    cfg_path.write_text(cfg_path.read_text(encoding="utf-8").replace("12", "13"), encoding="utf-8")
    with pytest.raises(PersistenceError):
        load_neural_model(out_dir)

    # Path traversal in manifest MUST be rejected
    bad_dir = tmp_path / "ae_traversal"
    save_neural_model(ae, bad_dir)
    m_path = bad_dir / "manifest.json"
    m_data = json.loads(m_path.read_text(encoding="utf-8"))
    m_data["state_file"] = "../escape.pt"
    m_path.write_text(json.dumps(m_data), encoding="utf-8")
    with pytest.raises(PersistenceError):
        load_neural_model(bad_dir)

    # Weights-only artifact refuses automatic reconstruction without model
    wo_dir = tmp_path / "ae_weights_only"
    save_neural_model(ae, wo_dir, weights_only=True)
    with pytest.raises(PersistenceError):
        load_neural_model(wo_dir)
    fresh = lm.build_from_config(ae.get_config())
    load_neural_model(wo_dir, model=fresh)
    assert torch.allclose(fresh.predict(x), expected)

    # Shared / tied tensors survive save + load (including under safetensors!)
    class TiedNet(lm.models.NeuralModel):
        def __init__(self) -> None:
            super().__init__()
            self.a = torch.nn.Linear(4, 4, bias=False)
            self.b = torch.nn.Linear(4, 4, bias=False)
            self.b.weight = self.a.weight

        def forward(self, t: torch.Tensor) -> torch.Tensor:
            return self.b(self.a(t))

    tied = TiedNet()
    tied_dir = tmp_path / "tied"
    save_neural_model(tied, tied_dir, weights_only=True)
    tied2 = TiedNet()
    load_neural_model(tied_dir, model=tied2)
    z = torch.randn(2, 4)
    assert torch.allclose(tied.predict(z), tied2.predict(z))


def test_scenario_c_transfer_learning_selective_freeze_and_predict_modes() -> None:
    torch = pytest.importorskip("torch")
    from lambdamodels.models import (
        ClassificationHead,
        EncoderHeadModel,
        MLP,
        ReconstructionHead,
    )
    from lambdamodels.persistence import transfer_weights

    torch.manual_seed(0)
    pretrain_model = EncoderHeadModel(
        encoder=MLP(12, 8, hidden=[16], dropout=0.2),
        head=ReconstructionHead(8, 12),
    )
    clf_model = EncoderHeadModel(
        encoder=MLP(12, 8, hidden=[16], dropout=0.2),
        head=ClassificationHead(8, num_classes=3),
    )

    report = transfer_weights(
        source=pretrain_model,
        target=clf_model,
        include=["encoder.*"],
        strict_shapes=True,
    )
    assert len(report.transferred) > 0
    assert not report.incompatible
    assert not report.missing

    # Verify encoder weights match identically and source was not mutated
    x = torch.randn(4, 12)
    pretrain_model.eval()
    clf_model.eval()
    assert torch.allclose(pretrain_model.encode(x), clf_model.encode(x))

    # Selective freezing: freeze encoder, keep head trainable
    frozen_names = clf_model.freeze("encoder")
    assert len(frozen_names) > 0
    summary = clf_model.parameter_summary()
    assert summary["frozen"] > 0 and summary["trainable"] > 0

    # Mixed train/eval mode preserved + forward hooks executed during predict()
    clf_model.train()
    clf_model.encoder.eval()
    hooks_fired: list[int] = []
    clf_model.register_forward_hook(lambda mod, inp, out: hooks_fired.append(1))
    logits = clf_model.predict(x)
    assert logits.shape == (4, 3)
    assert len(hooks_fired) == 1
    assert clf_model.encoder.training is False
    assert clf_model.head.training is True

    # Overlapping parameter groups rejected
    with pytest.raises(ValueError, match="overlaps"):
        clf_model.parameter_groups({"g1": "encoder", "g2": "encoder.*"})

    # Unmatched selector rejected
    with pytest.raises(ValueError, match="did not match"):
        clf_model.freeze("nonexistent_submodule")


def test_scenario_d_classical_sklearn_interop_without_torch() -> None:
    pytest.importorskip("sklearn")
    from sklearn.base import clone, is_classifier, is_regressor
    from sklearn.pipeline import Pipeline
    from sklearn.utils.validation import check_is_fitted

    from lambdamodels.preprocessing import StandardScaler

    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 4))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)

    clf = lm.default_catalog().build("classical.random_forest_classifier", seed=0, n_estimators=10)
    reg = lm.default_catalog().build("classical.ridge_regressor", seed=0)
    svc_no_proba = lm.default_catalog().build("classical.svc", seed=0)
    svc_proba = lm.default_catalog().build("classical.svc", seed=0, probability=True)

    assert is_classifier(clf) and not is_regressor(clf)
    assert is_regressor(reg) and not is_classifier(reg)
    assert not hasattr(reg, "predict_proba")
    assert not hasattr(svc_no_proba, "predict_proba")
    assert hasattr(svc_proba, "predict_proba")
    assert describe_capabilities(svc_no_proba).can("predict_proba") is False
    assert describe_capabilities(svc_proba).can("predict_proba") is False  # unfitted!

    cloned = clone(clf)
    assert cloned is not clf and cloned.get_params() == clf.get_params()

    pipe = Pipeline([("scale", StandardScaler()), ("clf", clf)])
    pipe.fit(X, y)
    check_is_fitted(pipe.named_steps["clf"])
    assert pipe.predict_proba(X[:5]).shape == (5, 2)
    assert describe_capabilities(pipe.named_steps["clf"]).can("predict_proba") is True


def test_scenario_e_structured_fgw_and_kmedoids_clustering() -> None:
    from lambdamodels.clustering import KMedoids
    from lambdamodels.optimal_transport import (
        FGWMatrixBuilder,
        FusedGromovWassersteinDistance,
        InMemoryBlockStore,
        StructuredMeasure,
    )

    # 4 structured objects: two small triangles, two larger triangles
    m0 = StructuredMeasure.from_points(np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 0.8]]), features=np.zeros((3, 1)))
    m1 = StructuredMeasure.from_points(np.array([[0.0, 0.0], [1.05, 0.0], [0.5, 0.82]]), features=np.zeros((3, 1)))
    m2 = StructuredMeasure.from_points(np.array([[0.0, 0.0], [5.0, 0.0], [2.5, 4.0]]), features=np.full((3, 1), 10.0))
    m3 = StructuredMeasure.from_points(np.array([[0.0, 0.0], [5.1, 0.0], [2.5, 4.1]]), features=np.full((3, 1), 10.0))

    try:
        import ot  # noqa: F401
    except ImportError:
        # Exercise KMedoids on a synthetic structured dissimilarity matrix when POT is absent
        dissim = np.array(
            [
                [0.0, 0.1, 5.0, 5.2],
                [0.1, 0.0, 5.1, 5.0],
                [5.0, 5.1, 0.0, 0.2],
                [5.2, 5.0, 0.2, 0.0],
            ]
        )
    else:
        dist = FusedGromovWassersteinDistance(alpha=0.5)
        store = InMemoryBlockStore()
        res = FGWMatrixBuilder(dist, block_size=2).build([m0, m1, m2, m3], symmetric=True, block_store=store)
        assert res.values.shape == (4, 4)
        assert np.allclose(res.values, res.values.T, atol=1e-6)
        assert len(store) > 0
        dissim = res.values

    km = KMedoids(n_clusters=2, distance="precomputed", seed=0).cluster(dissim)
    assert km.n_clusters == 2
    assert km.labels[0] == km.labels[1]
    assert km.labels[2] == km.labels[3]
    assert km.labels[0] != km.labels[2]
    assert len(km.diagnostics["medoid_indices"]) == 2


def test_scenario_f_preprocessing_empty_features_and_train_only() -> None:
    pytest.importorskip("sklearn")
    from lambdamodels.preprocessing import PreprocessingPipeline, SimpleImputer, StandardScaler

    X_train = np.array([[1.0, np.nan, 2.0], [3.0, np.nan, 4.0], [5.0, np.nan, 6.0]])
    imp_keep = SimpleImputer(strategy="mean", keep_empty_features=True)
    out_keep = imp_keep.fit_transform(X_train)
    assert out_keep.shape == (3, 3) and np.all(out_keep[:, 1] == 0.0)

    imp_drop = SimpleImputer(strategy="mean", keep_empty_features=False)
    out_drop = imp_drop.fit_transform(X_train)
    assert out_drop.shape == (3, 2)

    pipe = PreprocessingPipeline([("imp", SimpleImputer(strategy="median", keep_empty_features=True)), ("sc", StandardScaler())])
    pipe.fit(X_train)
    mean_before = pipe.named_steps["sc"].backend.mean_.copy()
    X_val = np.array([[100.0, np.nan, 200.0]])
    _ = pipe.transform(X_val)
    assert np.array_equal(pipe.named_steps["sc"].backend.mean_, mean_before)


def test_scenario_g_lightweight_catalogue_without_heavy_backends() -> None:
    code = (
        "import sys, lambdamodels as lm\n"
        "from lambdamodels.core import ConfigurationError\n"
        "cat = lm.default_catalog()\n"
        "assert len(cat.list()) >= 190\n"
        "assert cat.describe('neural.grande').implementation_status == 'partial_core'\n"
        "assert 'properties' in cat.schema('neural.gcn')\n"
        "cat.validate({'type': 'neural.autoencoder', 'encoder': {'type': 'neural.mlp', 'in_features': 8, 'out_features': 4}, 'decoder': {'type': 'neural.mlp', 'in_features': 4, 'out_features': 8}})\n"
        "try:\n"
        "    cat.validate('neural.gcn', {'in_channels': -1, 'out_channels': 4})\n"
        "    raise AssertionError('Negative in_channels should fail')\n"
        "except ConfigurationError:\n"
        "    pass\n"
        "assert 'torch' not in sys.modules\n"
        "assert 'sklearn' not in sys.modules\n"
    )
    env = dict(os.environ, PYTHONPATH="src")
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0, proc.stderr


def test_scenario_h_external_extension_registration() -> None:
    class CustomScaler:
        def __init__(self, factor: float = 2.0) -> None:
            self.factor = factor

        def transform(self, x: np.ndarray) -> np.ndarray:
            return x * self.factor

    cat = ComponentCatalog()
    cat.register(
        ComponentDescriptor(
            id="external.custom_scaler",
            name="CustomScaler",
            description="User-defined scaling operator.",
            category="preprocessing",
            family=ModelFamily.PREPROCESSING,
            backend=BackendKind.NUMPY,
            learning_mechanism=LearningMechanism.STATELESS,
            target=CustomScaler,
            capabilities=CapabilityProfile(supports_transform=True),
        )
    )
    inst = cat.build({"type": "external.custom_scaler", "factor": 3.0})
    assert np.allclose(inst.transform(np.array([1.0, 2.0])), np.array([3.0, 6.0]))
