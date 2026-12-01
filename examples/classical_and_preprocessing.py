"""Example: Classical estimators and preprocessing pipeline without importing PyTorch."""

from __future__ import annotations

import sys

import numpy as np

import lambdamodels as lm
from lambdamodels.preprocessing import (
    PCATransformer,
    PreprocessingPipeline,
    SimpleImputer,
    StandardScaler,
)


def main() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 8))
    X[0, 2] = np.nan
    y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(int)

    pipe = PreprocessingPipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("pca", PCATransformer(n_components=4)),
        ]
    )
    X_train = pipe.fit_transform(X[:60])
    X_test = pipe.transform(X[60:])

    clf = lm.default_catalog().build("classical.random_forest_classifier", seed=0, n_estimators=30)
    clf.fit(X_train, y[:60])
    accuracy = float((clf.predict(X_test) == y[60:]).mean())
    assert "torch" not in sys.modules
    print(f"Classical RF accuracy={accuracy:.2f} (torch imported: {'torch' in sys.modules})")


if __name__ == "__main__":
    main()
