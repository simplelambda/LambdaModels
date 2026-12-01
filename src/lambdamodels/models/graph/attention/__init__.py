"Sparse and memory-bounded global structural graph attention."

from typing import TYPE_CHECKING

from lambdamodels.core.lazy import LazyExports

if TYPE_CHECKING:
    from lambdamodels.models.graph.attention.GATv2 import GATv2
    from lambdamodels.models.graph.attention.GATv2Layer import GATv2Layer
    from lambdamodels.models.graph.attention.GraphStructuralEncoding import (
        GraphStructuralEncoding,
    )
    from lambdamodels.models.graph.attention.GraphTransformer import GraphTransformer
    from lambdamodels.models.graph.attention.GraphTransformerLayer import (
        GraphTransformerLayer,
    )
    from lambdamodels.models.graph.attention.StructuralGraphTransformer import (
        StructuralGraphTransformer,
    )
    from lambdamodels.models.graph.attention.StructuralGraphTransformerLayer import (
        StructuralGraphTransformerLayer,
    )

LazyExports.install(
    __name__,
    {
        "GraphStructuralEncoding": (
            "lambdamodels.models.graph.attention.GraphStructuralEncoding",
            "GraphStructuralEncoding",
        ),
        "StructuralGraphTransformer": (
            "lambdamodels.models.graph.attention.StructuralGraphTransformer",
            "StructuralGraphTransformer",
        ),
        "StructuralGraphTransformerLayer": (
            "lambdamodels.models.graph.attention.StructuralGraphTransformerLayer",
            "StructuralGraphTransformerLayer",
        ),
        "GATv2": ("lambdamodels.models.graph.attention.GATv2", "GATv2"),
        "GATv2Layer": ("lambdamodels.models.graph.attention.GATv2Layer", "GATv2Layer"),
        "GraphTransformer": (
            "lambdamodels.models.graph.attention.GraphTransformer",
            "GraphTransformer",
        ),
        "GraphTransformerLayer": (
            "lambdamodels.models.graph.attention.GraphTransformerLayer",
            "GraphTransformerLayer",
        ),
    },
)
__all__ = [
    "GraphStructuralEncoding",
    "StructuralGraphTransformer",
    "StructuralGraphTransformerLayer",
    "GATv2",
    "GATv2Layer",
    "GraphTransformer",
    "GraphTransformerLayer",
]
