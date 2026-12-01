"""End-to-end LambdaTrain readiness scenarios and regression tests for strict transfer, graph transforms, routing, and live persistence."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import lambdamodels as lm
from lambdamodels.core import ConfigurationError, ContractError, PersistenceError


def test_masked_graph_pretraining_and_structural_consistency() -> None:
    """Scenario B: GraphData masking + geometric rotation + native PyTorch optimization step."""
    torch = pytest.importorskip("torch")
    from lambdamodels.models import GCN, ReconstructionHead
    from lambdamodels.transforms import (
        ComposeTransforms,
        CoordinateNoise,
        GraphData,
        GraphEdgeDrop,
        GraphNodeDrop,
        GraphNodeMask,
        GraphRotate3D,
        NodeMask,
    )

    # 1. Verify NodeMask -> CoordinateNoise composes cleanly and preserves masks & provenance
    x_raw = torch.randn(8, 3)
    res_simple = ComposeTransforms([NodeMask(0.5, seed=0), CoordinateNoise(0.05, seed=1)])(x_raw)
    assert res_simple.data.shape == (8, 3)
    assert "node_mask" in res_simple.masks
    assert res_simple.provenance == ("NodeMask", "CoordinateNoise")

    # 2. Verify structured GraphData pipeline: drop nodes, drop edges, mask features, rotate 3D
    torch.manual_seed(0)
    x = torch.randn(10, 6)
    pos = torch.randn(10, 3)
    vec = torch.randn(10, 2, 3)
    ei = torch.tensor(
        [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 3], [1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 0, 2]],
        dtype=torch.long,
    )
    ea = torch.randn(ei.shape[1], 4)
    node_ids = torch.arange(100, 110)
    graph = GraphData(
        x=x,
        edge_index=ei,
        pos=pos,
        edge_attr=ea,
        node_ids=node_ids,
        vector_features=vec,
        metadata={"edge_directions": torch.randn(ei.shape[1], 3), "custom_tag": "synth"},
    )

    pipeline = ComposeTransforms(
        [
            GraphNodeDrop(p=0.2, min_nodes=4, seed=42),
            GraphEdgeDrop(p=0.2, seed=43),
            GraphNodeMask(p=0.3, seed=44),
            GraphRotate3D(seed=45),
        ]
    )
    out = pipeline(graph)
    g2: GraphData = out.data

    assert 4 <= g2.num_nodes <= 10
    assert g2.pos.shape == (g2.num_nodes, 3)
    assert g2.vector_features.shape == (g2.num_nodes, 2, 3)
    assert g2.edge_attr.shape[0] == g2.num_edges
    if g2.num_edges > 0:
        assert int(g2.edge_index.max()) < g2.num_nodes and int(g2.edge_index.min()) >= 0
    # Correspondence to original node IDs preserved
    assert len(g2.node_ids) == g2.num_nodes
    assert all(int(nid) in range(100, 110) for nid in g2.node_ids)
    # Stale geometric cache explicitly invalidated, non-geometric metadata preserved
    assert "edge_directions" not in g2.metadata
    assert g2.metadata["custom_tag"] == "synth"
    assert "rotation_matrix" in g2.metadata
    # Rotation applied consistently to both pos and vector_features (inner products preserved!)
    kept_idx = out.indices["kept_node_indices"]
    orig_dots = (pos[kept_idx].unsqueeze(1) * vec[kept_idx]).sum(dim=-1)
    rot_dots = (g2.pos.unsqueeze(1) * g2.vector_features).sum(dim=-1)
    assert torch.allclose(orig_dots, rot_dots, atol=1e-5)

    # 3. Native PyTorch pretraining step with GCN + ReconstructionHead
    encoder = GCN(6, 8, hidden_channels=[12])
    head = ReconstructionHead(8, 6)
    opt = torch.optim.Adam(list(encoder.parameters()) + list(head.parameters()), lr=1e-2)
    recon = head(encoder(g2.x, g2.edge_index))
    target_orig = x[kept_idx]
    loss = torch.nn.functional.mse_loss(recon, target_orig)
    opt.zero_grad()
    loss.backward()
    opt.step()
    assert torch.isfinite(loss)


def test_strict_transfer_weights_and_transfer_learning_step() -> None:
    """Scenario C + strict failure regressions: unmatched selector, empty, shared conflict, ambiguous remap."""
    torch = pytest.importorskip("torch")
    from lambdamodels.models import ClassificationHead, EncoderHeadModel, MLP, ReconstructionHead
    from lambdamodels.persistence import transfer_weights

    torch.manual_seed(0)
    pretrain = EncoderHeadModel(MLP(10, 6, hidden=[12]), ReconstructionHead(6, 10))
    clf = EncoderHeadModel(MLP(10, 6, hidden=[12]), ClassificationHead(6, num_classes=3))

    # 1. Strict unmatched selector rejected WITHOUT modifying target
    before_w = clf.encoder.output.weight.detach().clone()
    with pytest.raises(ContractError) as exc_info:
        transfer_weights(pretrain, clf, include=["does.not.exist.*"])
    assert exc_info.value.code == "WEIGHT_TRANSFER_UNMATCHED_SELECTOR"
    assert torch.equal(clf.encoder.output.weight, before_w)

    # 2. Strict empty transfer rejected
    with pytest.raises(ContractError) as exc_info:
        transfer_weights(pretrain, clf, include=["head.*"], exclude=["head.*"])
    assert exc_info.value.code == "WEIGHT_TRANSFER_EMPTY"

    # 3. Strict shared-storage conflict rejected WITHOUT modifying target
    class TiedTarget(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = torch.nn.Linear(4, 4, bias=False)
            self.b = torch.nn.Linear(4, 4, bias=False)
            self.b.weight = self.a.weight

    tgt_tied = TiedTarget()
    orig_tied = tgt_tied.a.weight.detach().clone()
    conflicting_src = {"a.weight": torch.ones(4, 4), "b.weight": torch.zeros(4, 4)}
    with pytest.raises(ContractError) as exc_info:
        transfer_weights(conflicting_src, tgt_tied, strict_shared=True)
    assert exc_info.value.code == "WEIGHT_TRANSFER_SHARED_CONFLICT"
    assert torch.equal(tgt_tied.a.weight, orig_tied)

    # 4. Ambiguous key remapping rejected
    with pytest.raises(ContractError) as exc_info:
        transfer_weights(
            {"src1.weight": torch.ones(4, 4), "src2.weight": torch.ones(4, 4)},
            tgt_tied,
            remap={"src1.": "a.", "src2.": "a."},
        )
    assert exc_info.value.code == "WEIGHT_TRANSFER_AMBIGUOUS_REMAP"

    # 5. Valid transfer + selective freeze + native optimization step on head only
    report = transfer_weights(pretrain, clf, include=["encoder.*"])
    assert report.modified is True and len(report.transferred) > 0
    clf.freeze("encoder")
    enc_snapshot = {k: v.detach().clone() for k, v in clf.encoder.state_dict().items()}
    head_before = clf.head.head.output.weight.detach().clone()

    opt = torch.optim.SGD(clf.trainable_parameters(), lr=0.1)
    x = torch.randn(4, 10)
    y = torch.tensor([0, 1, 2, 1])
    loss = torch.nn.functional.cross_entropy(clf(x), y)
    opt.zero_grad()
    loss.backward()
    opt.step()

    for k, v in clf.encoder.state_dict().items():
        assert torch.equal(v, enc_snapshot[k]), f"Frozen encoder param {k} changed!"
    assert not torch.equal(clf.head.head.output.weight, head_before)


def test_structured_representation_routing_and_persistence(tmp_path: Path) -> None:
    """Scenario D & E: StructuredModel routing, direct Python complete persistence, head replacement, and stale config detection."""
    torch = pytest.importorskip("torch")
    from lambdamodels.models import (
        ClassificationHead,
        EncoderHeadModel,
        MLP,
        ProjectionHead,
        ReconstructionHead,
        StructuredModel,
    )
    from lambdamodels.persistence import load_neural_model, save_neural_model

    # 1. Structured representation routing to 3 distinct heads
    class DualRepEncoder(lm.models.NeuralModel):
        def __init__(self) -> None:
            super().__init__()
            self.node_net = MLP(8, 12)
            self.coord_net = MLP(8, 3)

        def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            node_h = self.node_net(x)
            return {
                "node_features": node_h,
                "graph_features": node_h.mean(dim=0, keepdim=True),
                "coordinates": self.coord_net(x),
            }

    routed = StructuredModel(
        encoder=DualRepEncoder(),
        heads={
            "cls": ClassificationHead(12, num_classes=4),
            "proj": ProjectionHead(12, 6, l2_normalize=True),
            "recon": ReconstructionHead(3, 3),
        },
        routes={"cls": "node_features", "proj": "graph_features", "recon": "coordinates"},
    )
    x = torch.randn(5, 8)
    res = routed(x, return_representations=True)
    assert res["outputs"]["cls"].shape == (5, 4)
    assert res["outputs"]["proj"].shape == (1, 6)
    assert torch.allclose(res["outputs"]["proj"].norm(dim=-1), torch.ones(1), atol=1e-5)
    assert res["outputs"]["recon"].shape == (5, 3)
    (res["outputs"]["cls"].sum() + res["outputs"]["proj"].sum() + res["outputs"]["recon"].sum()).backward()

    # 2. Directly constructed EncoderHeadModel saves in mode="complete" (NOT weights_only!)
    direct = EncoderHeadModel(MLP(16, 8, hidden=[12]), ClassificationHead(8, num_classes=2))
    p1 = tmp_path / "direct_v1"
    save_neural_model(direct, p1, mode="complete")
    restored1 = load_neural_model(p1)
    z = torch.randn(3, 16)
    assert torch.allclose(restored1.predict(z), direct.predict(z))

    # 3. Replacing head dynamically updates live get_config() and reconstructs with new head!
    direct.head = ClassificationHead(8, num_classes=5)
    p2 = tmp_path / "direct_v2"
    save_neural_model(direct, p2, mode="complete")
    restored2 = load_neural_model(p2)
    assert restored2.predict(z).shape == (3, 5)
    assert torch.allclose(restored2.predict(z), direct.predict(z))

    # 4. Unserializable custom module refused in mode="complete" (never silently downgraded)
    with pytest.raises(PersistenceError) as exc_info:
        save_neural_model(routed, tmp_path / "unserializable", mode="complete")
    assert exc_info.value.code == "UNSERIALIZABLE_ARCHITECTURE"

    # 5. Stale cached config detected on mutated non-composite catalog model
    gcn = lm.default_catalog().build("neural.gcn", {"in_channels": 8, "out_channels": 4})
    gcn.layers[0] = torch.nn.Linear(8, 99)
    with pytest.raises(ConfigurationError) as exc_info2:
        gcn.get_config()
    assert exc_info2.value.code == "STALE_CONFIGURATION"
