"""Relation-aware and multi-aggregation graph message-passing models."""

from lambdamodels.models.graph.message_passing.DegreeScaler import DegreeScaler
from lambdamodels.models.graph.message_passing.GINE import GINE
from lambdamodels.models.graph.message_passing.GINELayer import GINELayer
from lambdamodels.models.graph.message_passing.NNConv import NNConv
from lambdamodels.models.graph.message_passing.NNConvLayer import NNConvLayer
from lambdamodels.models.graph.message_passing.PNA import PNA
from lambdamodels.models.graph.message_passing.PNAAggregator import PNAAggregator
from lambdamodels.models.graph.message_passing.PNALayer import PNALayer
from lambdamodels.models.graph.message_passing.RelationalGCN import RelationalGCN
from lambdamodels.models.graph.message_passing.RelationalGCNLayer import (
    RelationalGCNLayer,
)

__all__ = [
    "GINE",
    "NNConv",
    "DegreeScaler",
    "GINELayer",
    "NNConvLayer",
    "PNA",
    "PNAAggregator",
    "PNALayer",
    "RelationalGCN",
    "RelationalGCNLayer",
]
