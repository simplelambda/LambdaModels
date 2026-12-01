"""Native scikit-learn classical estimators baseline."""

from __future__ import annotations

from typing import Any

from lambdamodels.models.classical.base import ClassicalEstimator


class SklearnEstimator(ClassicalEstimator):
    """Mature scikit-learn classical estimators usable without PyTorch.

    Covers linear/logistic models, decision trees, random forests, extra trees,
    gradient boosting, and support vector machines.
    """

    # (module, class_name, supports_random_state, supports_predict_proba, supports_n_jobs)
    ALGORITHMS = {
        "linear_regression": ("sklearn.linear_model", "LinearRegression", False, False, True),
        "ridge_regressor": ("sklearn.linear_model", "Ridge", True, False, False),
        "lasso_regressor": ("sklearn.linear_model", "Lasso", True, False, False),
        "logistic_regression": ("sklearn.linear_model", "LogisticRegression", True, True, False),
        "decision_tree_classifier": ("sklearn.tree", "DecisionTreeClassifier", True, True, False),
        "decision_tree_regressor": ("sklearn.tree", "DecisionTreeRegressor", True, False, False),
        "random_forest_classifier": (
            "sklearn.ensemble",
            "RandomForestClassifier",
            True,
            True,
            True,
        ),
        "random_forest_regressor": ("sklearn.ensemble", "RandomForestRegressor", True, False, True),
        "extra_trees_classifier": ("sklearn.ensemble", "ExtraTreesClassifier", True, True, True),
        "extra_trees_regressor": ("sklearn.ensemble", "ExtraTreesRegressor", True, False, True),
        "gradient_boosting_classifier": (
            "sklearn.ensemble",
            "GradientBoostingClassifier",
            True,
            True,
            False,
        ),
        "gradient_boosting_regressor": (
            "sklearn.ensemble",
            "GradientBoostingRegressor",
            True,
            False,
            False,
        ),
        "svc": ("sklearn.svm", "SVC", True, False, False),
        "svr": ("sklearn.svm", "SVR", False, False, False),
    }
    BACKEND_NAME = "scikit-learn"
    PACKAGE_NAME = "scikit-learn"
    INSTALL_EXTRA = "classical"


def _make_builder(algorithm: str) -> Any:
    def builder(
        *,
        parameters: dict[str, Any] | None = None,
        seed: int = 0,
        threads: int = 1,
        **extra_params: Any,
    ) -> SklearnEstimator:
        merged = {**(parameters or {}), **extra_params}
        return SklearnEstimator(algorithm, merged, seed=seed, threads=threads)

    builder.__name__ = f"build_{algorithm}"
    builder.__doc__ = f"Construct a SklearnEstimator for ``{algorithm}``."
    return builder


build_linear_regression = _make_builder("linear_regression")
build_ridge_regressor = _make_builder("ridge_regressor")
build_lasso_regressor = _make_builder("lasso_regressor")
build_logistic_regression = _make_builder("logistic_regression")
build_decision_tree_classifier = _make_builder("decision_tree_classifier")
build_decision_tree_regressor = _make_builder("decision_tree_regressor")
build_random_forest_classifier = _make_builder("random_forest_classifier")
build_random_forest_regressor = _make_builder("random_forest_regressor")
build_extra_trees_classifier = _make_builder("extra_trees_classifier")
build_extra_trees_regressor = _make_builder("extra_trees_regressor")
build_gradient_boosting_classifier = _make_builder("gradient_boosting_classifier")
build_gradient_boosting_regressor = _make_builder("gradient_boosting_regressor")
build_svc = _make_builder("svc")
build_svr = _make_builder("svr")
