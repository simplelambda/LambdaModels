"""Tests for classical estimators and the complete preprocessing subsystem (PyTorch-free)."""

from __future__ import annotations

import numpy as np
import pytest

import lambdamodels as lm
from lambdamodels.core import ContractError, MissingDependencyError
from lambdamodels.models.classical import SklearnEstimator
from lambdamodels.preprocessing import (
    CategoricalFeatureEncoder,
    IterativeImputer,
    KNNImputer,
    Log1pTransformer,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    PCATransformer,
    PowerTransformer,
    PreprocessingPipeline,
    QuantileTransformer,
    RobustScaler,
    SelectKBestSelector,
    SimpleImputer,
    StandardScaler,
    TrainStandardizer,
    VarianceThresholdSelector,
)


def test_all_sklearn_classical_estimators_and_capabilities() -> None:
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(7)
    X = rng.normal(size=(50, 5))
    y_clf = (X[:, 0] - X[:, 1] > 0).astype(int)
    y_reg = 3.0 * X[:, 0] + X[:, 2] + rng.normal(scale=0.1, size=50)

    cat = lm.default_catalog()
    for desc in cat.list(category="model", backend="scikit-learn"):
        est = cat.build(desc.id, seed=42)
        assert est.provenance()["backend"] == "scikit-learn"
        if desc.capabilities.supports_predict_proba:
            est.fit(X, y_clf)
            assert est.predict(X[:4]).shape == (4,)
            if est.capabilities["predict_proba"]:
                assert hasattr(est, "predict_proba")
                assert est.predict_proba(X[:4]).shape == (4, 2)
            else:
                assert not hasattr(est, "predict_proba")
        else:
            est.fit(X, y_reg)
            assert est.predict(X[:4]).shape == (4,)
            assert not hasattr(est, "predict_proba")

        cloned = est.clone()
        assert not cloned.is_fitted
        assert cloned.get_params() == est.get_params()


def test_classical_resource_override_rejected() -> None:
    pytest.importorskip("sklearn")
    est = SklearnEstimator("random_forest_classifier", {"n_jobs": 4})
    with pytest.raises(ContractError):
        est.fit(np.ones((6, 2)), np.array([0, 1, 0, 1, 0, 1]))


def test_optional_boosting_adapters_report_missing_dependency() -> None:
    cat = lm.default_catalog()
    for cid in ("classical.xgboost_classifier", "classical.lightgbm_classifier", "classical.catboost_classifier"):
        est = cat.build(cid)
        try:
            est.fit(np.random.randn(20, 3), np.random.randint(0, 2, 20))
        except MissingDependencyError as exc:
            assert exc.extra == "boosting"


def test_categorical_encoder_missing_unknown_and_state_roundtrip() -> None:
    enc = CategoricalFeatureEncoder(return_tensors="np")
    train_rows = [["cat", 1], ["dog", 2], ["cat", None], [float("nan"), 1]]
    encoded = enc.fit_transform(train_rows)
    assert encoded.shape == (4, 2)
    assert encoded[2, 1] == 0 and encoded[3, 0] == 0
    assert enc.cardinalities == (3, 3)

    unseen = enc.transform([["bird", 999]])
    assert unseen.tolist() == [[0, 0]]
    assert enc.cardinalities == (3, 3)  # transform never grows vocabulary

    restored = CategoricalFeatureEncoder(return_tensors="np")
    restored.load_state_dict(enc.state_dict())
    assert np.array_equal(restored.transform(train_rows), encoded)


def test_train_standardizer_prevents_split_leakage() -> None:
    rng = np.random.default_rng(0)
    X_train = rng.normal(loc=5.0, scale=2.0, size=(20, 3))
    X_val = rng.normal(loc=5.0, scale=2.0, size=(10, 3))

    with pytest.raises(ContractError):
        TrainStandardizer().fit(
            X_train,
            ids=[f"r{i}" for i in range(20)],
            splits=["train"] * 19 + ["val"],
        )

    ts = TrainStandardizer().fit(
        X_train,
        ids=[f"r{i}" for i in range(20)],
        splits=["train"] * 20,
        fold="fold-1",
    )
    with pytest.raises(ContractError):
        ts.transform(X_val, fold="fold-2")
    with pytest.raises(ContractError):
        ts.fit(X_train, ids=[f"r{i}" for i in range(20)], splits=["train"] * 20, fold="fold-1")

    Z = ts.transform(X_val, fold="fold-1")
    assert np.allclose(ts.inverse_transform(Z, fold="fold-1"), X_val)
    restored = TrainStandardizer.from_state_dict(ts.state_dict())
    assert np.allclose(restored.transform(X_val, fold="fold-1"), Z)


def test_full_preprocessing_components_and_pipeline() -> None:
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(1)
    X = np.abs(rng.normal(loc=2.0, scale=1.0, size=(30, 5)))
    y = (X[:, 0] > 2.0).astype(int)
    X_miss = X.copy()
    X_miss[0, 0] = np.nan
    X_miss[4, 3] = np.nan

    for imp in [
        SimpleImputer(strategy="constant", fill_value=0.0),
        SimpleImputer(strategy="mean"),
        SimpleImputer(strategy="median"),
        KNNImputer(n_neighbors=3),
        IterativeImputer(max_iter=3, random_state=0),
    ]:
        out = imp.fit_transform(X_miss)
        assert out.shape == X.shape and np.isfinite(out).all()

    for sc in [StandardScaler(), MinMaxScaler(), RobustScaler()]:
        z = sc.fit_transform(X)
        assert np.allclose(sc.inverse_transform(z), X, atol=1e-6)

    cats = [["a", "x"], ["b", "y"], ["a", "x"]]
    ord_enc = OrdinalEncoder().fit(cats)
    assert ord_enc.transform([["unseen", "x"]])[0, 0] == -1
    ohe = OneHotEncoder().fit(cats)
    assert ohe.transform([["unseen", "x"]]).shape == (1, 4)

    log1p = Log1pTransformer()
    assert np.allclose(log1p.inverse_transform(log1p.fit_transform(X)), X)
    assert PowerTransformer().fit_transform(X).shape == X.shape
    assert QuantileTransformer(n_quantiles=10).fit_transform(X).shape == X.shape
    assert PCATransformer(n_components=3).fit_transform(X).shape == (30, 3)
    assert VarianceThresholdSelector(threshold=0.0).fit_transform(X).shape == X.shape
    assert SelectKBestSelector(score_func="f_classif", k=2).fit_transform(X, y).shape == (30, 2)

    pipe = PreprocessingPipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("pca", PCATransformer(n_components=2)),
    ])
    with pytest.raises(ContractError):
        pipe.transform(X_miss)
    Xt = pipe.fit_transform(X_miss)
    assert Xt.shape == (30, 2)
    assert np.allclose(pipe.transform(X_miss), Xt)
