"""Tests for safe persistence separating configuration from learned state."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from lambdamodels.core import MissingDependencyError, PersistenceError
from lambdamodels.persistence import (
    inspect_classical_artifact,
    load_classical_model,
    load_neural_model,
    load_stateful_component,
    save_classical_model,
    save_neural_model,
    save_stateful_component,
)
from lambdamodels.preprocessing import CategoricalFeatureEncoder, TrainStandardizer


def test_neural_model_persistence_roundtrip_and_tamper_detection(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from lambdamodels.models import MLP

    torch.manual_seed(0)
    model = MLP(
        in_features=8,
        out_features=3,
        hidden_layers=[
            {"units": 16, "activation": "gelu", "normalization": "layer_norm", "dropout": 0.0},
            {"units": 16, "activation": "silu", "normalization": "rms_norm", "dropout": 0.0},
        ],
        residual=True,
    )
    x = torch.randn(4, 8)
    expected = model.predict(x)

    artifact_dir = tmp_path / "mlp_artifact"
    save_neural_model(model, artifact_dir)
    assert (artifact_dir / "manifest.json").exists()
    assert (artifact_dir / "config.json").exists()

    with pytest.raises(FileExistsError):
        save_neural_model(model, artifact_dir, overwrite=False)

    reloaded = load_neural_model(artifact_dir)
    assert torch.allclose(reloaded.predict(x), expected)

    # Tampering with weights triggers SHA-256 verification failure
    weights_file = next(p for p in artifact_dir.iterdir() if p.name.startswith("weights."))
    weights_file.write_bytes(weights_file.read_bytes() + b"corrupted")
    with pytest.raises(PersistenceError):
        load_neural_model(artifact_dir)


def test_stateful_component_persistence_roundtrip(tmp_path: Path) -> None:
    enc = CategoricalFeatureEncoder(return_tensors="np").fit([["a", "x"], ["b", "y"]])
    enc_dir = tmp_path / "cat_enc"
    save_stateful_component(enc, enc_dir)
    restored = load_stateful_component(enc_dir, CategoricalFeatureEncoder)
    assert np.array_equal(restored.transform([["a", "y"], ["unseen", "x"]]), enc.transform([["a", "y"], ["unseen", "x"]]))

    ts = TrainStandardizer().fit(
        np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
        ids=["a", "b", "c"],
        splits=["train", "train", "train"],
        fold="f0",
    )
    ts_dir = tmp_path / "std"
    save_stateful_component(ts, ts_dir)
    ts_restored = load_stateful_component(ts_dir, TrainStandardizer)
    assert np.allclose(ts_restored.transform([[2.0, 3.0]], fold="f0"), ts.transform([[2.0, 3.0]], fold="f0"))


def test_classical_persistence_skops_or_explicit_missing_dependency(tmp_path: Path) -> None:
    pytest.importorskip("sklearn")
    from lambdamodels.models.classical import SklearnEstimator

    est = SklearnEstimator("decision_tree_classifier", {"max_depth": 2}, seed=0)
    X = np.array([[0.0, 0.0], [1.0, 1.0], [0.1, 0.2], [0.9, 0.8]])
    y = np.array([0, 1, 0, 1])
    est.fit(X, y)

    out_dir = tmp_path / "dt_artifact"
    try:
        import skops  # noqa: F401
    except ImportError:
        with pytest.raises(MissingDependencyError) as exc_info:
            save_classical_model(est, out_dir)
        assert exc_info.value.extra == "persistence"
    else:
        save_classical_model(est, out_dir)
        untrusted = inspect_classical_artifact(out_dir)
        reloaded = load_classical_model(out_dir, trusted_types=untrusted)
        assert np.array_equal(reloaded.predict(X), est.predict(X))
