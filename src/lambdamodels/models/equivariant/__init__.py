"E(n)-equivariant graph models with no compiled dependency."

from typing import TYPE_CHECKING

from lambdamodels.core.lazy import LazyExports

if TYPE_CHECKING:
    from lambdamodels.models.equivariant.EGNN import EGNN
    from lambdamodels.models.equivariant.EGNNLayer import EGNNLayer
    from lambdamodels.models.equivariant.EquivariantOutputMode import (
        EquivariantOutputMode,
    )
    from lambdamodels.models.equivariant.EquivariantTensorAdapter import (
        EquivariantTensorAdapter,
    )
    from lambdamodels.models.equivariant.GVP import GVP
    from lambdamodels.models.equivariant.GVPGNN import GVPGNN
    from lambdamodels.models.equivariant.GVPGNNLayer import GVPGNNLayer
    from lambdamodels.models.equivariant.PaiNN import PaiNN
    from lambdamodels.models.equivariant.PaiNNLayer import PaiNNLayer
    from lambdamodels.models.equivariant.TensorFieldNetwork import TensorFieldNetwork
    from lambdamodels.models.equivariant.VectorDropout import VectorDropout

LazyExports.install(
    __name__,
    {
        "EGNN": ("lambdamodels.models.equivariant.EGNN", "EGNN"),
        "EGNNLayer": ("lambdamodels.models.equivariant.EGNNLayer", "EGNNLayer"),
        "EquivariantOutputMode": (
            "lambdamodels.models.equivariant.EquivariantOutputMode",
            "EquivariantOutputMode",
        ),
        "EquivariantTensorAdapter": (
            "lambdamodels.models.equivariant.EquivariantTensorAdapter",
            "EquivariantTensorAdapter",
        ),
        "TensorFieldNetwork": (
            "lambdamodels.models.equivariant.TensorFieldNetwork",
            "TensorFieldNetwork",
        ),
        "GVP": ("lambdamodels.models.equivariant.GVP", "GVP"),
        "GVPGNN": ("lambdamodels.models.equivariant.GVPGNN", "GVPGNN"),
        "GVPGNNLayer": ("lambdamodels.models.equivariant.GVPGNNLayer", "GVPGNNLayer"),
        "PaiNN": ("lambdamodels.models.equivariant.PaiNN", "PaiNN"),
        "PaiNNLayer": ("lambdamodels.models.equivariant.PaiNNLayer", "PaiNNLayer"),
        "VectorDropout": ("lambdamodels.models.equivariant.VectorDropout", "VectorDropout"),
    },
)
__all__ = [
    "EGNN",
    "EGNNLayer",
    "EquivariantOutputMode",
    "EquivariantTensorAdapter",
    "TensorFieldNetwork",
    "GVP",
    "GVPGNN",
    "GVPGNNLayer",
    "PaiNN",
    "PaiNNLayer",
    "VectorDropout",
]
