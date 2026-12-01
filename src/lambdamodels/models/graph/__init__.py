"Composable graph neural-network layers and model stacks."

from typing import TYPE_CHECKING

from lambdamodels.core.lazy import LazyExports

if TYPE_CHECKING:
    from lambdamodels.models.graph.attention import (
        GATv2,
        GATv2Layer,
        GraphStructuralEncoding,
        GraphTransformer,
        GraphTransformerLayer,
        StructuralGraphTransformer,
        StructuralGraphTransformerLayer,
    )
    from lambdamodels.models.equivariant import (
        EGNN,
        GVP,
        GVPGNN,
        EGNNLayer,
        EquivariantOutputMode,
        EquivariantTensorAdapter,
        GVPGNNLayer,
        PaiNN,
        PaiNNLayer,
        TensorFieldNetwork,
        VectorDropout,
    )
    from lambdamodels.models.graph.GAT import GAT
    from lambdamodels.models.graph.GATLayer import GATLayer
    from lambdamodels.models.graph.GCN import GCN
    from lambdamodels.models.graph.GCNLayer import GCNLayer
    from lambdamodels.models.equivariant.geometric import (
        CosineCutoff,
        DimeNet,
        DimeNetBasis,
        DimeNetInteraction,
        DimeNetPlusPlusInteraction,
        GaussianRadialBasis,
        GraphTriplets,
        SchNet,
        SchNetLayer,
        SineRadialBasis,
    )
    from lambdamodels.models.graph.GIN import GIN
    from lambdamodels.models.graph.GINLayer import GINLayer
    from lambdamodels.models.graph.GraphReadout import GraphReadout
    from lambdamodels.models.graph.GraphSAGE import GraphSAGE
    from lambdamodels.models.graph.GraphSAGELayer import GraphSAGELayer
    from lambdamodels.models.graph.GraphSelfLoopFill import GraphSelfLoopFill
    from lambdamodels.models.graph.message_passing import (
        GINE,
        PNA,
        DegreeScaler,
        GINELayer,
        NNConv,
        NNConvLayer,
        PNAAggregator,
        PNALayer,
        RelationalGCN,
        RelationalGCNLayer,
    )
    from lambdamodels.models.graph.validation import edge_geometry

LazyExports.install(
    __name__,
    {
        "GINE": ("lambdamodels.models.graph.message_passing", "GINE"),
        "NNConv": ("lambdamodels.models.graph.message_passing", "NNConv"),
        "GraphStructuralEncoding": (
            "lambdamodels.models.graph.attention",
            "GraphStructuralEncoding",
        ),
        "StructuralGraphTransformer": (
            "lambdamodels.models.graph.attention",
            "StructuralGraphTransformer",
        ),
        "StructuralGraphTransformerLayer": (
            "lambdamodels.models.graph.attention",
            "StructuralGraphTransformerLayer",
        ),
        "GVP": ("lambdamodels.models.equivariant", "GVP"),
        "GVPGNN": ("lambdamodels.models.equivariant", "GVPGNN"),
        "GVPGNNLayer": ("lambdamodels.models.equivariant", "GVPGNNLayer"),
        "PaiNN": ("lambdamodels.models.equivariant", "PaiNN"),
        "PaiNNLayer": ("lambdamodels.models.equivariant", "PaiNNLayer"),
        "VectorDropout": ("lambdamodels.models.equivariant", "VectorDropout"),
        "CosineCutoff": ("lambdamodels.models.equivariant.geometric", "CosineCutoff"),
        "DimeNet": ("lambdamodels.models.equivariant.geometric", "DimeNet"),
        "DimeNetBasis": ("lambdamodels.models.equivariant.geometric", "DimeNetBasis"),
        "DimeNetInteraction": ("lambdamodels.models.equivariant.geometric", "DimeNetInteraction"),
        "DimeNetPlusPlusInteraction": (
            "lambdamodels.models.equivariant.geometric",
            "DimeNetPlusPlusInteraction",
        ),
        "GaussianRadialBasis": ("lambdamodels.models.equivariant.geometric", "GaussianRadialBasis"),
        "GraphTriplets": ("lambdamodels.models.equivariant.geometric", "GraphTriplets"),
        "SchNet": ("lambdamodels.models.equivariant.geometric", "SchNet"),
        "SchNetLayer": ("lambdamodels.models.equivariant.geometric", "SchNetLayer"),
        "SineRadialBasis": ("lambdamodels.models.equivariant.geometric", "SineRadialBasis"),
        "GINELayer": ("lambdamodels.models.graph.message_passing", "GINELayer"),
        "NNConvLayer": ("lambdamodels.models.graph.message_passing", "NNConvLayer"),
        "edge_geometry": ("lambdamodels.models.graph.validation", "edge_geometry"),
        "DegreeScaler": ("lambdamodels.models.graph.message_passing", "DegreeScaler"),
        "EGNN": ("lambdamodels.models.equivariant", "EGNN"),
        "EGNNLayer": ("lambdamodels.models.equivariant", "EGNNLayer"),
        "EquivariantOutputMode": (
            "lambdamodels.models.equivariant",
            "EquivariantOutputMode",
        ),
        "EquivariantTensorAdapter": (
            "lambdamodels.models.equivariant",
            "EquivariantTensorAdapter",
        ),
        "GAT": ("lambdamodels.models.graph.GAT", "GAT"),
        "GATLayer": ("lambdamodels.models.graph.GATLayer", "GATLayer"),
        "GATv2": ("lambdamodels.models.graph.attention", "GATv2"),
        "GATv2Layer": ("lambdamodels.models.graph.attention", "GATv2Layer"),
        "GCN": ("lambdamodels.models.graph.GCN", "GCN"),
        "GCNLayer": ("lambdamodels.models.graph.GCNLayer", "GCNLayer"),
        "GIN": ("lambdamodels.models.graph.GIN", "GIN"),
        "GINLayer": ("lambdamodels.models.graph.GINLayer", "GINLayer"),
        "GraphReadout": ("lambdamodels.models.graph.GraphReadout", "GraphReadout"),
        "GraphSAGE": ("lambdamodels.models.graph.GraphSAGE", "GraphSAGE"),
        "GraphSAGELayer": ("lambdamodels.models.graph.GraphSAGELayer", "GraphSAGELayer"),
        "GraphSelfLoopFill": ("lambdamodels.models.graph.GraphSelfLoopFill", "GraphSelfLoopFill"),
        "GraphTransformer": ("lambdamodels.models.graph.attention", "GraphTransformer"),
        "GraphTransformerLayer": ("lambdamodels.models.graph.attention", "GraphTransformerLayer"),
        "PNA": ("lambdamodels.models.graph.message_passing", "PNA"),
        "PNAAggregator": ("lambdamodels.models.graph.message_passing", "PNAAggregator"),
        "PNALayer": ("lambdamodels.models.graph.message_passing", "PNALayer"),
        "RelationalGCN": ("lambdamodels.models.graph.message_passing", "RelationalGCN"),
        "RelationalGCNLayer": ("lambdamodels.models.graph.message_passing", "RelationalGCNLayer"),
        "TensorFieldNetwork": ("lambdamodels.models.equivariant", "TensorFieldNetwork"),
    },
)
__all__ = [
    "GINE",
    "NNConv",
    "GraphStructuralEncoding",
    "StructuralGraphTransformer",
    "StructuralGraphTransformerLayer",
    "GVP",
    "GVPGNN",
    "GVPGNNLayer",
    "PaiNN",
    "PaiNNLayer",
    "VectorDropout",
    "CosineCutoff",
    "DimeNet",
    "DimeNetBasis",
    "DimeNetInteraction",
    "DimeNetPlusPlusInteraction",
    "GaussianRadialBasis",
    "GraphTriplets",
    "SchNet",
    "SchNetLayer",
    "SineRadialBasis",
    "GINELayer",
    "NNConvLayer",
    "edge_geometry",
    "DegreeScaler",
    "EGNN",
    "EGNNLayer",
    "EquivariantOutputMode",
    "EquivariantTensorAdapter",
    "GAT",
    "GATLayer",
    "GATv2",
    "GATv2Layer",
    "GCN",
    "GCNLayer",
    "GIN",
    "GINLayer",
    "GraphReadout",
    "GraphSAGE",
    "GraphSAGELayer",
    "GraphSelfLoopFill",
    "GraphTransformer",
    "GraphTransformerLayer",
    "PNA",
    "PNAAggregator",
    "PNALayer",
    "RelationalGCN",
    "RelationalGCNLayer",
    "TensorFieldNetwork",
]
