"""Machine-readable contract, configuration, registry, and persistence errors."""

from __future__ import annotations

from typing import Any


class LambdaModelsError(Exception):
    """Base exception for LambdaModels domain errors."""


class ContractError(ValueError, LambdaModelsError):
    """A public modelling, configuration, or operator contract was not satisfied."""

    def __init__(self, code: str, message: str, **details: Any) -> None:
        super().__init__(message)
        self.code = code
        self.details = details

    def to_dict(self) -> dict[str, Any]:
        """Serialize the error into a stable machine-readable mapping."""
        return {
            "code": self.code,
            "message": str(self),
            "details": self.details,
            "translation_key": f"lambdamodels.errors.{self.code}",
        }


class ConfigurationError(ContractError):
    """Raised when a declarative or typed component configuration is invalid."""

    def __init__(
        self, message: str, *, code: str = "INVALID_CONFIGURATION", **details: Any
    ) -> None:
        super().__init__(code, message, **details)


class UnknownComponentError(ContractError):
    """Raised when a requested component identifier or alias is not registered."""

    def __init__(self, identifier: str, **details: Any) -> None:
        super().__init__(
            "UNKNOWN_COMPONENT",
            f"Unknown LambdaModels component {identifier!r}.",
            identifier=identifier,
            **details,
        )


class MissingDependencyError(ImportError, LambdaModelsError):
    """Raised when an optional backend dependency is required but not installed."""

    def __init__(self, package: str, extra: str, *, feature: str | None = None) -> None:
        context = f" for {feature}" if feature else ""
        super().__init__(
            f"Optional dependency {package!r} is required{context}. "
            f"Install it with `pip install lambdamodels[{extra}]`."
        )
        self.package = package
        self.extra = extra
        self.feature = feature


class PersistenceError(ContractError):
    """Raised when saving or loading a model artifact fails validation or trust checks."""

    def __init__(self, code: str, message: str, **details: Any) -> None:
        super().__init__(code, message, **details)
