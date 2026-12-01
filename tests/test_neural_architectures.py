"""Tests for all migrated neural model families, gradients, invariance, and equivariance."""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")

from lambdamodels.models import (
    CNN2D,
    EGNN,
    GAT,
    GCN,
    GIN,
    GINE,
    GRANDE,
    GVPGNN,
    MLP,
    NODE,
    PNA,
    SAINT,
    SIREN,
    AutoEncoder,
    AutoInt,
    ConformerModel,
    ConvNeXt2D,
    DeepFM,
    DeepONet,
    DeepSets,
    DimeNet,
    EnsembleModel,
    FeaturePyramidNetwork2D,
    FourierNeuralOperator1D,
    FTTransformer,
    GATv2,
    GaussianDiffusion,
    GradTree,
    GraphSAGE,
    GraphTransformer,
    GRUModel,
    LSTMModel,
    MixtureOfExperts,
    MobileNetV2,
    MultiTaskModel,
    NeuralCDE,
    NeuralODE,
    NNConv,
    ObliviousDecisionTree,
    PaiNN,
    RelationalGCN,
    ResidualMLP,
    ResNet2D,
    RNNModel,
    SchNet,
    SetTransformer,
    SiameseModel,
    StateSpaceAdapter,
    StructuralGraphTransformer,
    TabNet,
    TemporalConvNet,
    TensorFieldNetwork,
    TransformerDecoderModel,
    TransformerEncoderModel,
    TransformerSeq2Seq,
    UNet2D,
    VariationalAutoEncoder,
    VectorQuantizedAutoEncoder,
    VisionTransformer2D,
)


def _first_tensor(out: object) -> torch.Tensor:
    if isinstance(out, torch.Tensor):
        return out
    if isinstance(out, tuple):
        return _first_tensor(out[0])
    if isinstance(out, dict):
        for val in out.values():
            if isinstance(val, torch.Tensor):
                return val
    if hasattr(out, "output") and isinstance(out.output, torch.Tensor):
        return out.output
    raise TypeError(f"Could not extract tensor from {type(out)}")


def _check_grad_and_predict(model: torch.nn.Module, *args: torch.Tensor, **kwargs: object) -> object:
    model.train()
    out = model(*args, **kwargs)
    tensor = _first_tensor(out)
    assert torch.isfinite(tensor).all()
    tensor.sum().backward()
    has_grad = any(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in model.parameters()
        if p.requires_grad
    )
    assert has_grad
    model.zero_grad()
    pred = model.predict(*args, **kwargs)
    assert model.training is True
    return pred


def test_dense_and_tabular_models() -> None:
    x = torch.randn(4, 8)
    cat = torch.randint(0, 4, (4, 2))
    _check_grad_and_predict(MLP(8, 3, hidden=[16, 16], residual=True), x)
    _check_grad_and_predict(ResidualMLP(8, 3, hidden_features=16, num_blocks=2), x)
    _check_grad_and_predict(AutoInt(8, [4, 4], 3, embedding_features=8, num_heads=2, num_layers=1), x, cat)
    _check_grad_and_predict(DeepFM(8, [4, 4], out_features=3, embedding_features=8, hidden_features=(16,)), x, cat)
    _check_grad_and_predict(FTTransformer(8, [4, 4], 3, d_model=8, num_heads=2, num_layers=1), x, cat)
    _check_grad_and_predict(SAINT(8, [4, 4], 3, d_model=8, num_heads=2, num_layers=1), x, cat)
    _check_grad_and_predict(TabNet(8, 3, hidden_features=8, num_steps=2), x)


def test_graph_models() -> None:
    x = torch.randn(6, 8)
    edge_index = torch.tensor([[0, 1, 2, 3, 4, 5, 1, 2], [1, 2, 0, 4, 5, 3, 0, 1]], dtype=torch.long)
    edge_attr = torch.randn(edge_index.shape[1], 4)
    edge_type = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.long)

    _check_grad_and_predict(GCN(8, 4, hidden_channels=[16]), x, edge_index)
    _check_grad_and_predict(GAT(8, 4, hidden_channels=[16], heads=2), x, edge_index)
    _check_grad_and_predict(GATv2(8, 4, hidden_channels=[16], heads=2), x, edge_index)
    _check_grad_and_predict(GIN(8, 4, hidden_channels=[16]), x, edge_index)
    _check_grad_and_predict(GINE(8, 4, edge_channels=4, hidden_channels=(16,)), x, edge_index, edge_attr)
    _check_grad_and_predict(GraphSAGE(8, 4, hidden_channels=[16]), x, edge_index)
    _check_grad_and_predict(NNConv(8, 4, edge_channels=4, hidden_channels=(16,), conditioner_channels=16), x, edge_index, edge_attr)
    _check_grad_and_predict(PNA(8, 4, hidden_channels=[16]), x, edge_index)
    _check_grad_and_predict(RelationalGCN(8, 4, num_relations=2, hidden_channels=[16]), x, edge_index, edge_type)
    _check_grad_and_predict(GraphTransformer(8, 4, hidden_channels=[16], heads=2), x, edge_index)
    deg = torch.ones(1, 6, dtype=torch.long)
    spd = torch.zeros(1, 6, 6, dtype=torch.long)
    _check_grad_and_predict(StructuralGraphTransformer(8, 4, hidden_channels=16, num_layers=1, num_heads=2), x.unsqueeze(0), spd, deg, deg)


def test_equivariant_and_geometric_models_with_e3_symmetry() -> None:
    from lambdamodels.models.equivariant.geometric import GraphTriplets
    from lambdamodels.models.graph.validation import edge_geometry

    torch.manual_seed(0)
    x = torch.randn(5, 8)
    pos = torch.randn(5, 3)
    edge_index = torch.tensor([[0, 1, 2, 3, 4, 1, 2, 3], [1, 2, 3, 4, 0, 0, 1, 2]], dtype=torch.long)
    distances, directions = edge_geometry(pos, edge_index)
    triplets = GraphTriplets.from_edges(edge_index, num_nodes=5)
    angles = triplets.angles(pos, edge_index)

    # E(3) invariance check for EGNN scalar output
    egnn = EGNN(8, 4, hidden_channels=[16]).eval()
    angle = math.pi / 3
    rot = torch.tensor(
        [[math.cos(angle), -math.sin(angle), 0.0], [math.sin(angle), math.cos(angle), 0.0], [0.0, 0.0, 1.0]]
    )
    shift = torch.tensor([[1.5, -2.0, 0.75]])
    out1 = egnn(x, edge_index, pos)
    out2 = egnn(x, edge_index, pos @ rot.T + shift)
    assert torch.allclose(out1, out2, atol=1e-5)

    _check_grad_and_predict(EGNN(8, 4, hidden_channels=[16]), x, edge_index, pos)
    _check_grad_and_predict(GVPGNN(8, 4, scalar_channels=16, vector_channels=4, num_layers=1), x, edge_index, directions.unsqueeze(1))
    _check_grad_and_predict(PaiNN(8, 4, hidden_channels=16, num_layers=1, num_radial=8), x, edge_index, distances, directions)
    _check_grad_and_predict(
        TensorFieldNetwork(scalar_in_channels=8, scalar_out_channels=4, vector_in_channels=2, vector_out_channels=2, radial_hidden_channels=16),
        x,
        torch.randn(5, 2, 3),
        edge_index,
        pos,
    )
    _check_grad_and_predict(SchNet(8, 4, hidden_channels=16, num_layers=1, num_radial=8), x, edge_index, distances)
    _check_grad_and_predict(DimeNet(8, 4, hidden_channels=16, num_layers=1, num_radial=4, num_spherical=3), x, edge_index, distances, triplets, angles)


def test_vision_models() -> None:
    img = torch.randn(2, 3, 32, 32)
    _check_grad_and_predict(CNN2D(3, 4, hidden_channels=[8, 16]), img)
    _check_grad_and_predict(ResNet2D(3, out_features=4, stage_channels=(8, 16), blocks_per_stage=(1, 1), stage_strides=(1, 2)), img)
    _check_grad_and_predict(UNet2D(3, 2, stage_channels=(8, 16), blocks_per_stage=1), img)
    _check_grad_and_predict(ConvNeXt2D(3, out_features=4, stage_channels=(8, 16), blocks_per_stage=(1, 1)), img)
    _check_grad_and_predict(MobileNetV2(3, out_features=4, stage_channels=(8, 16), blocks_per_stage=(1, 1), stage_strides=(1, 2), expansion_ratios=(1.0, 2.0)), img)
    _check_grad_and_predict(VisionTransformer2D(3, patch_size=8, image_size=32, d_model=16, num_heads=2, num_layers=1, out_features=4), img)

    backbone = ResNet2D(3, out_features=None, stage_channels=(8, 16), blocks_per_stage=(1, 1), stage_strides=(1, 2))
    fpn = FeaturePyramidNetwork2D(backbone, out_channels=8)
    fpn_out = fpn(img)
    assert isinstance(fpn_out, tuple) and len(fpn_out) == 2


def test_sequence_and_set_models() -> None:
    seq = torch.randn(2, 6, 8)
    _check_grad_and_predict(RNNModel(8, 16, out_features=4), seq)
    _check_grad_and_predict(GRUModel(8, 16, out_features=4), seq)
    _check_grad_and_predict(LSTMModel(8, 16, out_features=4), seq)
    _check_grad_and_predict(TemporalConvNet(8, [16, 16], out_features=4), seq)
    _check_grad_and_predict(ConformerModel(8, d_model=16, num_heads=2, num_layers=1, out_features=4, convolution_kernel_size=3), seq)
    _check_grad_and_predict(TransformerEncoderModel(8, d_model=16, num_heads=2, num_layers=1, out_features=4), seq)
    _check_grad_and_predict(TransformerDecoderModel(8, 8, d_model=16, num_heads=2, num_layers=1, out_features=4), seq, seq)
    _check_grad_and_predict(TransformerSeq2Seq(8, 8, 4, d_model=16, num_heads=2, encoder_layers=1, decoder_layers=1), seq, seq)
    _check_grad_and_predict(StateSpaceAdapter(torch.nn.Linear(8, 4)), seq)

    # Permutation invariance for DeepSets and SetTransformer
    pts = torch.randn(2, 5, 8)
    perm = torch.tensor([3, 0, 4, 1, 2])
    ds = DeepSets(8, 4, embedding_dim=16, encoder_hidden=(16,), decoder_hidden=(16,)).eval()
    assert torch.allclose(ds(pts), ds(pts[:, perm, :]), atol=1e-5)
    st = SetTransformer(8, 4, d_model=16, num_heads=2, num_layers=1).eval()
    assert torch.allclose(st(pts), st(pts[:, perm, :]), atol=1e-5)


def test_differentiable_trees_composition_generative_and_scientific() -> None:
    x = torch.randn(4, 8)
    _check_grad_and_predict(ObliviousDecisionTree(8, 3, depth=3), x)
    _check_grad_and_predict(NODE(8, 3, num_trees=4, depth=3), x)
    _check_grad_and_predict(GradTree(8, 3, depth=3), x)
    _check_grad_and_predict(GRANDE(8, 3, depth=3, num_estimators=4), x)

    _check_grad_and_predict(AutoEncoder(MLP(8, 4), MLP(4, 8)), x)
    _check_grad_and_predict(VariationalAutoEncoder(MLP(8, 8), MLP(4, 8), encoder_features=8, latent_features=4), x)
    _check_grad_and_predict(EnsembleModel([MLP(8, 3), MLP(8, 3)]), x)
    _check_grad_and_predict(MixtureOfExperts([MLP(8, 3), MLP(8, 3)], gate=MLP(8, 2)), x)
    _check_grad_and_predict(MultiTaskModel(MLP(8, 8), {"a": MLP(8, 2), "b": MLP(8, 3)}), x)
    _check_grad_and_predict(SiameseModel(MLP(8, 4)), x, x)
    _check_grad_and_predict(VectorQuantizedAutoEncoder(MLP(8, 4), MLP(4, 8), num_codes=8, code_features=4), x)
    diff = GaussianDiffusion(MLP(8, 8))
    t = torch.randint(0, 10, (4,))
    noisy, noise = diff.add_noise(x, t)
    assert noisy.shape == x.shape and noise.shape == x.shape

    _check_grad_and_predict(SIREN(8, 3, hidden=2, hidden_features=16), x)
    _check_grad_and_predict(DeepONet(MLP(8, 32), MLP(3, 32), latent_features=16, out_features=2), x, torch.randn(4, 3))
    _check_grad_and_predict(FourierNeuralOperator1D(4, 2, width=8, modes=4, num_layers=2), torch.randn(2, 16, 4))
    class _TimeInvariantDynamics(torch.nn.Module):
        def __init__(self, in_dim: int, out_dim: int) -> None:
            super().__init__()
            self.net = MLP(in_dim, out_dim, hidden=[16])

        def forward(self, t: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
            del t
            return self.net(state)

    class _CDEField(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = MLP(8, 8 * 4, hidden=[16])

        def forward(self, t: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
            del t
            return self.net(state).view(state.shape[0], 8, 4)

    _check_grad_and_predict(NeuralODE(_TimeInvariantDynamics(8, 8)), x, torch.tensor([0.0, 0.5, 1.0]))
    _check_grad_and_predict(
        NeuralCDE(_CDEField(), input_channels=4, hidden_channels=8, initial_encoder=MLP(4, 8), output=MLP(8, 2)),
        torch.randn(2, 5, 4),
        torch.linspace(0.0, 1.0, 5),
    )
