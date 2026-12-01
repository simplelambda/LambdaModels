"""Distances between complete structured objects, independent of neural point distances."""

from typing import TYPE_CHECKING

from lambdamodels.core.lazy import LazyExports

if TYPE_CHECKING:
    from .FGWBarycenter import FGWBarycenter
    from .FGWBarycenterResult import FGWBarycenterResult
    from .FGWMatrixBlock import FGWMatrixBlock
    from .FGWMatrixBuilder import FGWMatrixBuilder
    from .FGWMatrixResult import FGWMatrixResult
    from .FGWResult import FGWResult
    from .FusedGromovWassersteinDistance import FusedGromovWassersteinDistance
    from .StructuredMeasure import StructuredMeasure
    from .validation import validate_dissimilarity

LazyExports.install(
    __name__,
    {
        name: (f"lambdamodels.optimal_transport.{name}", name)
        for name in (
            "FGWResult",
            "FusedGromovWassersteinDistance",
            "StructuredMeasure",
            "FGWBarycenter",
            "FGWBarycenterResult",
            "FGWBlockStore",
    "FGWMatrixBuilder",
    "InMemoryBlockStore",
            "FGWMatrixBlock",
            "FGWMatrixResult",
        )
    }
    | {"validate_dissimilarity": ("lambdamodels.optimal_transport.validation", "validate_dissimilarity"),
        "FGWBlockStore": ("lambdamodels.optimal_transport.FGWMatrixBuilder", "FGWBlockStore"),
        "InMemoryBlockStore": ("lambdamodels.optimal_transport.FGWMatrixBuilder", "InMemoryBlockStore")},
)

__all__ = [
    "FGWBarycenter",
    "FGWBarycenterResult",
    "FGWBlockStore",
    "FGWMatrixBuilder",
    "InMemoryBlockStore",
    "FGWMatrixBlock",
    "FGWMatrixResult",
    "FGWResult",
    "FusedGromovWassersteinDistance",
    "StructuredMeasure",
    "validate_dissimilarity",
]
