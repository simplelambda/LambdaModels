"""Base interoperable contract for classical self-fitting estimators.

Designed for full native Scikit-learn interoperability (``sklearn.base.clone``,
``is_classifier``, ``is_regressor``, ``check_is_fitted``, ``Pipeline``,
``GridSearchCV``) without requiring PyTorch or eagerly importing scikit-learn.
"""

from __future__ import annotations

import copy
import importlib
import importlib.metadata
import json
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from lambdamodels.core.capabilities import EffectiveCapabilities
from lambdamodels.core.errors import ContractError, MissingDependencyError


def _thread_limit_context(threads: int) -> Any:
    try:
        from threadpoolctl import threadpool_limits

        return threadpool_limits(limits=threads)
    except ImportError:
        return nullcontext()


class _ConditionalMethod:
    """Descriptor that exposes a method ONLY when a predicate on the instance holds.

    This ensures ``hasattr(estimator, "predict_proba")`` is ``False`` for
    regressors and ``SVC(probability=False)``, avoiding dummy methods that fail
    at runtime.
    """

    def __init__(self, check: Callable[[Any], bool], fn: Callable[..., Any]) -> None:
        self._check = check
        self._fn = fn

    def __get__(self, obj: Any, objtype: type[Any] | None = None) -> Any:
        if obj is None:
            return self._fn
        if not self._check(obj):
            raise AttributeError(
                f"{type(obj).__name__}({obj.algorithm!r}) does not support {self._fn.__name__!r} "
                "under its current configuration."
            )
        return self._fn.__get__(obj, objtype)


class ClassicalEstimator:
    """Backend-interoperable classical estimator with explicit seed, threads, and capabilities.

    Follows scikit-learn estimator conventions:
    - ``__init__`` stores arguments verbatim without mutating them so
      ``sklearn.base.clone()`` works seamlessly.
    - ``_estimator_type`` and ``__sklearn_tags__`` advertise classifier vs
      regressor identity accurately to ``is_classifier`` / ``is_regressor``.
    - ``__sklearn_is_fitted__`` integrates with ``check_is_fitted``.
    - ``predict_proba`` is exposed *only* when supported by both the algorithm
      and current configuration (e.g. ``SVC(probability=True)``).
    """

    # algorithm -> (module, class_name, supports_random_state, default_predict_proba, supports_n_jobs)
    ALGORITHMS: dict[str, tuple[str, str, bool, bool, bool]] = {}
    CLASSIFIER_ALGORITHMS: frozenset[str] = frozenset(
        {
            "logistic_regression",
            "decision_tree_classifier",
            "random_forest_classifier",
            "extra_trees_classifier",
            "gradient_boosting_classifier",
            "svc",
            "xgboost_classifier",
            "lightgbm_classifier",
            "catboost_classifier",
        }
    )
    BACKEND_NAME: str = "scikit-learn"
    PACKAGE_NAME: str = "scikit-learn"
    INSTALL_EXTRA: str = "classical"
    STATE_VERSION: str = "lambdamodels-classical-estimator-v1"

    def __init__(
        self,
        algorithm: str,
        parameters: dict[str, Any] | None = None,
        seed: int = 0,
        threads: int = 1,
    ) -> None:
        if (
            algorithm not in self.ALGORITHMS
            or type(threads) is not int
            or threads < 1
            or type(seed) is not int
            or not 0 <= seed < 2**32
        ):
            raise ContractError(
                "INVALID_ESTIMATOR",
                f"Unknown algorithm {algorithm!r} or invalid seed/threads.",
            )
        if parameters is not None:
            if not isinstance(parameters, dict):
                raise ContractError("INVALID_PARAMETERS", "parameters must be a dict or None.")
            try:
                json.dumps(parameters, allow_nan=False)
            except (ValueError, TypeError) as exc:
                raise ContractError(
                    "INVALID_PARAMETERS", "Estimator parameters must be finite JSON values."
                ) from exc
        # Store arguments verbatim for sklearn.base.clone compatibility
        self.algorithm = algorithm
        self.parameters = parameters
        self.seed = seed
        self.threads = threads
        self._estimator: Any = None

    @property
    def _estimator_type(self) -> str:
        return "classifier" if self.algorithm in self.CLASSIFIER_ALGORITHMS else "regressor"

    def __sklearn_tags__(self) -> Any:
        from sklearn.utils._tags import ClassifierTags, RegressorTags, Tags, TargetTags

        is_clf = self._estimator_type == "classifier"
        return Tags(
            estimator_type=self._estimator_type,
            target_tags=TargetTags(required=True),
            classifier_tags=ClassifierTags() if is_clf else None,
            regressor_tags=None if is_clf else RegressorTags(),
        )

    def __sklearn_is_fitted__(self) -> bool:
        return self._estimator is not None

    @property
    def is_fitted(self) -> bool:
        return self._estimator is not None

    @property
    def backend_estimator(self) -> Any:
        """Return the underlying fitted native estimator (or None if unfitted)."""
        return self._estimator

    @property
    def classes_(self) -> Any:
        if self._estimator is None or not hasattr(self._estimator, "classes_"):
            raise AttributeError("classes_ is only available on fitted classifiers.")
        return self._estimator.classes_

    @property
    def capabilities(self) -> dict[str, Any]:
        _, _, _, has_proba, _ = self.ALGORITHMS[self.algorithm]
        params = self.parameters or {}
        supports_proba = has_proba or (
            self.algorithm == "svc" and params.get("probability") is True
        )
        return {
            "fit": True,
            "fit_sample_weight": True,
            "multioutput": self.algorithm.startswith(
                ("decision_tree", "random_forest", "extra_trees", "linear_regression", "ridge")
            ),
            "predict": True,
            "predict_proba": supports_proba,
            "transform": False,
            "differentiable": False,
            "device": "cpu",
        }

    def effective_capabilities(self) -> EffectiveCapabilities:
        """Return four-layer capabilities distinguishing config and fitted state."""
        caps = self.capabilities
        try:
            importlib.metadata.version(self.PACKAGE_NAME)
            backend_installed = True
        except importlib.metadata.PackageNotFoundError:
            backend_installed = False
        return EffectiveCapabilities(
            intrinsic={
                "fit": True,
                "predict": True,
                "differentiable": False,
                "classifier": self._estimator_type == "classifier",
                "regressor": self._estimator_type == "regressor",
            },
            config_dependent={
                "predict_proba": bool(caps["predict_proba"]),
                "multioutput": bool(caps["multioutput"]),
            },
            state_dependent={
                "is_fitted": self.is_fitted,
                "predict": self.is_fitted,
                "predict_proba": self.is_fitted and bool(caps["predict_proba"]),
            },
            environment_dependent={
                "backend_installed": backend_installed,
                "cuda_available": False,
            },
        )

    def provenance(self) -> dict[str, Any]:
        """Return backend identity and configuration without importing the backend."""
        try:
            version = importlib.metadata.version(self.PACKAGE_NAME)
        except importlib.metadata.PackageNotFoundError:
            version = None
        return {
            "backend": self.BACKEND_NAME,
            "backend_version": version,
            "algorithm": self.algorithm,
            "parameters": copy.deepcopy(dict(self.parameters or {})),
            "seed": self.seed,
            "threads": self.threads,
            "capabilities": self.capabilities,
        }

    def get_config(self) -> dict[str, Any]:
        return {
            "type": f"classical.{self.algorithm}",
            "parameters": copy.deepcopy(dict(self.parameters or {})),
            "seed": self.seed,
            "threads": self.threads,
        }

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        del deep
        return {
            "algorithm": self.algorithm,
            "parameters": self.parameters,
            "seed": self.seed,
            "threads": self.threads,
        }

    def set_params(self, **params: Any) -> ClassicalEstimator:
        if "algorithm" in params:
            algo = params.pop("algorithm")
            if algo not in self.ALGORITHMS:
                raise ContractError("INVALID_ESTIMATOR", f"Unknown algorithm {algo!r}.")
            self.algorithm = algo
        if "seed" in params:
            self.seed = params.pop("seed")
        if "threads" in params:
            self.threads = params.pop("threads")
        if "parameters" in params:
            self.parameters = params.pop("parameters")
        if params:
            merged = dict(self.parameters or {})
            merged.update(params)
            self.parameters = merged
        self._estimator = None
        return self

    def clone(self) -> ClassicalEstimator:
        """Return an unfitted copy with identical hyperparameters."""
        return type(self)(
            self.algorithm,
            copy.deepcopy(self.parameters),
            seed=self.seed,
            threads=self.threads,
        )

    def _resolve_backend_class(self) -> type[Any]:
        module, name, _, _, _ = self.ALGORITHMS[self.algorithm]
        try:
            return getattr(importlib.import_module(module), name)
        except ImportError as exc:
            raise MissingDependencyError(
                self.PACKAGE_NAME, self.INSTALL_EXTRA, feature=self.algorithm
            ) from exc

    def _build_backend_kwargs(self) -> dict[str, Any]:
        _, _, seeded, _, supports_n_jobs = self.ALGORITHMS[self.algorithm]
        params = copy.deepcopy(dict(self.parameters or {}))
        if "random_state" in params or "n_jobs" in params:
            raise ContractError(
                "RESOURCE_OVERRIDE",
                "Use explicit seed/threads arguments instead of hidden random_state/n_jobs overrides.",
            )
        if seeded:
            params["random_state"] = self.seed
        if supports_n_jobs:
            params["n_jobs"] = self.threads
        return params

    def fit(self, X: Any, y: Any, *, sample_weight: Any = None) -> ClassicalEstimator:
        """Fit the native backend estimator under explicit thread bounds."""
        cls = self._resolve_backend_class()
        params = self._build_backend_kwargs()
        with _thread_limit_context(self.threads):
            model = cls(**params)
            self._estimator = (
                model.fit(X, y)
                if sample_weight is None
                else model.fit(X, y, sample_weight=sample_weight)
            )
        return self

    def predict(self, X: Any) -> Any:
        if self._estimator is None:
            raise ContractError("UNFITTED_STATE", "Fit or load the estimator before predicting.")
        with _thread_limit_context(self.threads):
            return self._estimator.predict(X)

    def _predict_proba_impl(self, X: Any) -> Any:
        if self._estimator is None:
            raise ContractError("UNFITTED_STATE", "Fit or load the estimator before predicting.")
        with _thread_limit_context(self.threads):
            return self._estimator.predict_proba(X)

    predict_proba = _ConditionalMethod(
        lambda self: bool(self.capabilities["predict_proba"]),
        _predict_proba_impl,
    )

    def score(self, X: Any, y: Any, sample_weight: Any = None) -> float:
        if self._estimator is None:
            raise ContractError("UNFITTED_STATE", "Fit or load the estimator before scoring.")
        with _thread_limit_context(self.threads):
            if sample_weight is None:
                return float(self._estimator.score(X, y))
            return float(self._estimator.score(X, y, sample_weight=sample_weight))

    def save(self, file: str | Path, *, overwrite: bool = False) -> Path:
        """Persist fitted estimator safely via ``skops`` (never raw pickle)."""
        if self._estimator is None:
            raise ContractError("UNFITTED_STATE", "No fitted estimator to save.")
        try:
            sio = importlib.import_module("skops.io")
        except ImportError as exc:
            raise MissingDependencyError(
                "skops", "persistence", feature="ClassicalEstimator.save"
            ) from exc
        destination = Path(file)
        if destination.exists() and not overwrite:
            raise FileExistsError(
                f"Refusing to overwrite existing file {destination}; pass overwrite=True."
            )
        destination.parent.mkdir(parents=True, exist_ok=True)
        sio.dump(
            {
                "estimator": self._estimator,
                "algorithm": self.algorithm,
                "parameters": dict(self.parameters or {}),
                "seed": self.seed,
                "threads": self.threads,
                "state_version": self.STATE_VERSION,
                "provenance": self.provenance(),
            },
            destination,
        )
        return destination

    @staticmethod
    def inspect_file(file: str | Path) -> list[str]:
        """Inspect a ``skops`` artifact and return types requiring explicit trust."""
        try:
            sio = importlib.import_module("skops.io")
        except ImportError as exc:
            raise MissingDependencyError(
                "skops", "persistence", feature="ClassicalEstimator.inspect_file"
            ) from exc
        return list(sio.get_untrusted_types(file=file))

    @classmethod
    def load(cls, file: str | Path, *, trusted_types: list[str]) -> ClassicalEstimator:
        """Load a ``skops`` artifact only after caller approves exact untrusted types."""
        try:
            sio = importlib.import_module("skops.io")
        except ImportError as exc:
            raise MissingDependencyError(
                "skops", "persistence", feature="ClassicalEstimator.load"
            ) from exc
        if set(trusted_types) != set(cls.inspect_file(file)):
            raise ContractError(
                "UNTRUSTED_TYPES",
                "Approve the exact types returned by inspect_file() before loading.",
            )
        state = sio.load(file, trusted=trusted_types)
        if not isinstance(state, dict) or state.get("state_version") not in {
            cls.STATE_VERSION,
            "sklearn-estimator-v1",
        }:
            raise ContractError("CONTRACT_VERSION", "Unsupported estimator artifact version.")
        result = cls(
            state["algorithm"],
            state["parameters"],
            seed=state["seed"],
            threads=state["threads"],
        )
        expected_cls = result._resolve_backend_class()
        if not isinstance(state["estimator"], expected_cls):
            raise ContractError(
                "INVALID_STATE",
                "Deserialized estimator type differs from declared algorithm.",
            )
        result._estimator = state["estimator"]
        return result
