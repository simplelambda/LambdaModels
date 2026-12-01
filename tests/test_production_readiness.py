"""Comprehensive regression tests for production readiness, scientific correctness, and interoperability."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

import lambdamodels as lm
from lambdamodels.core import (
    ClassifierProtocol,
    ConfigurationError,
    ContractError,
    NativeNeuralModuleProtocol,
    PersistenceError,
    ProbabilisticClassifierProtocol,
)
from lambdamodels.models import (
    MLP,
    ClassificationHead,
    EncoderHeadModel,
    architecture_fingerprint,
    count_parameters,
    freeze_parameters,
    parameter_summary,
    predict_module,
    select_parameter_groups,
    unfreeze_parameters,
)
from lambdamodels.models.classical import SklearnEstimator
from lambdamodels.persistence import (
    load_neural_model,
    save_neural_model,
    transfer_weights,
)
from lambdamodels.transforms import (
    ComposeTransforms,
    GraphData,
    GraphEdgeDrop,
    GraphNodeDrop,
    RandomApply,
    RandomChoice,
    RandomRotation3D,
)

# ---------------------------------------------------------------------------
# Priority 1: Complete Static Configuration Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("spec", "expected_code"),
    [
        (
            {"type": "neural.gcn", "in_channels": 8, "out_channels": 4, "bias": "false"},
            "INVALID_PARAMETER_TYPE",
        ),
        (
            {"type": "neural.gcn", "in_channels": None, "out_channels": 4},
            "INVALID_PARAMETER_TYPE",
        ),
        (
            {"type": "neural.gcn", "in_channels": True, "out_channels": 4},
            "INVALID_PARAMETER_TYPE",
        ),
        (
            {"type": "clustering.dbscan", "eps": -1.0},
            "OUT_OF_RANGE",
        ),
        (
            {"type": "clustering.dbscan", "eps": 0.0},
            "OUT_OF_RANGE",
        ),
        (
            {
                "type": "classical.random_forest_classifier",
                "parameters": {"not_a_real_param": 123},
            },
            "INVALID_PARAMETER_TYPE",
        ),
        (
            {
                "type": "classical.random_forest_classifier",
                "not_a_real_param": 123,
            },
            "UNKNOWN_PARAMETERS",
        ),
        (
            {
                "type": "neural.mlp",
                "in_features": 4,
                "out_features": 2,
                "activation": {"name": "relu", "bogus": 1},
            },
            "UNKNOWN_PARAMETERS",
        ),
        (
            {
                "type": "neural.mlp",
                "in_features": 4,
                "out_features": 2,
                "activation": {"name": "leaky_relu", "negative_slope": "bad"},
            },
            "INVALID_PARAMETER_TYPE",
        ),
    ],
)
def test_priority1_strict_static_config_validation(spec: dict[str, Any], expected_code: str) -> None:
    cat = lm.default_catalog()
    with pytest.raises(ConfigurationError) as exc_info:
        cat.validate(spec)
    assert exc_info.value.code == expected_code


def test_priority1_valid_nested_activation_and_classical_params_accepted() -> None:
    cat = lm.default_catalog()
    cat.validate(
        {
            "type": "neural.mlp",
            "in_features": 4,
            "out_features": 2,
            "hidden": [8],
            "activation": {"name": "leaky_relu", "negative_slope": 0.2},
        }
    )
    cat.validate(
        {
            "type": "classical.random_forest_classifier",
            "parameters": {"n_estimators": 10, "max_depth": 4},
            "seed": 7,
            "threads": 1,
        }
    )


# ---------------------------------------------------------------------------
# Priority 2: Architectural Identity & Reproducible Persistence
# ---------------------------------------------------------------------------


def test_priority2_nonparametric_activation_mutation_rejects_stale_config_and_load(
    tmp_path: Path,
) -> None:
    cat = lm.default_catalog()
    gcn = cat.build(
        {
            "type": "neural.gcn",
            "in_channels": 8,
            "hidden_channels": [16],
            "out_channels": 4,
            "activation": "relu",
            "dropout": 0.1,
        }
    )
    orig_cfg = gcn.get_config()
    orig_fp = architecture_fingerprint(gcn)

    # Mutate activation ReLU -> Tanh (parameter names & shapes are 100% unchanged!)
    gcn.activations[0] = nn.Tanh()
    assert architecture_fingerprint(gcn) != orig_fp

    with pytest.raises(ConfigurationError) as cfg_exc:
        gcn.get_config()
    assert cfg_exc.value.code == "STALE_CONFIGURATION"

    with pytest.raises(PersistenceError) as save_exc:
        save_neural_model(gcn, tmp_path / "mutated", mode="complete")
    assert save_exc.value.code == "UNSERIALIZABLE_ARCHITECTURE"

    # Even if caller forces the stale config explicitly, save_neural_model refuses to publish!
    forced_dir = tmp_path / "forced"
    with pytest.raises(PersistenceError) as forced_exc:
        save_neural_model(gcn, forced_dir, mode="complete", config=orig_cfg)
    assert forced_exc.value.code == "ARCHITECTURE_MISMATCH"
    assert not forced_dir.exists()

    # weights_only mode remains explicitly allowed when caller supplies matching architecture
    save_neural_model(gcn, tmp_path / "weights_only", mode="weights_only")
    gcn2 = cat.build(orig_cfg)
    gcn2.activations[0] = nn.Tanh()
    loaded = load_neural_model(tmp_path / "weights_only", model=gcn2)
    assert loaded is gcn2


def test_section1_persistence_numerical_precision_double_and_bfloat16(tmp_path: Path) -> None:
    cat = lm.default_catalog()
    model_f64 = cat.build(
        {"type": "neural.mlp", "in_features": 6, "out_features": 3, "hidden": [10]}
    ).double()
    x64 = torch.randn(4, 6, dtype=torch.float64)
    y64 = model_f64.predict(x64)

    art64 = tmp_path / "mlp_f64"
    save_neural_model(model_f64, art64, mode="complete")
    loaded_f64 = load_neural_model(art64)
    assert all(p.dtype == torch.float64 for p in loaded_f64.parameters())
    assert torch.equal(y64, loaded_f64.predict(x64))

    model_bf16 = cat.build(
        {"type": "neural.mlp", "in_features": 6, "out_features": 3, "hidden": [10]}
    ).to(torch.bfloat16)
    x_bf16 = torch.randn(4, 6, dtype=torch.bfloat16)
    y_bf16 = model_bf16.predict(x_bf16)

    art_bf16 = tmp_path / "mlp_bf16"
    save_neural_model(model_bf16, art_bf16, mode="complete")
    loaded_bf16 = load_neural_model(art_bf16)
    assert all(p.dtype == torch.bfloat16 for p in loaded_bf16.parameters())
    assert torch.equal(y_bf16, loaded_bf16.predict(x_bf16))


def test_section1_persistence_shared_parameters_strict_and_preserved(tmp_path: Path) -> None:
    cat = lm.default_catalog()
    tied = cat.build({"type": "neural.mlp", "in_features": 4, "out_features": 4, "hidden": [4, 4]})
    tied.linears[1].weight = tied.linears[0].weight

    # Complete save must refuse because config reconstructs untied independent parameters
    bad_dir = tmp_path / "tied_complete"
    with pytest.raises(PersistenceError) as exc_info:
        save_neural_model(tied, bad_dir, mode="complete")
    assert exc_info.value.code in {"UNSERIALIZABLE_ARCHITECTURE", "ARCHITECTURE_MISMATCH"}
    assert not bad_dir.exists()

    # weights_only save + load into a matching tied model preserves parameter sharing
    wo_dir = tmp_path / "tied_weights_only"
    save_neural_model(tied, wo_dir, mode="weights_only")
    target_tied = cat.build(
        {"type": "neural.mlp", "in_features": 4, "out_features": 4, "hidden": [4, 4]}
    )
    target_tied.linears[1].weight = target_tied.linears[0].weight
    load_neural_model(wo_dir, model=target_tied, strict=True)
    assert target_tied.linears[1].weight is target_tied.linears[0].weight
    assert torch.equal(target_tied.linears[0].weight, tied.linears[0].weight)

    # Loading tied weights into an UNTIED target under strict=True must fail
    target_untied = cat.build(
        {"type": "neural.mlp", "in_features": 4, "out_features": 4, "hidden": [4, 4]}
    )
    with pytest.raises(PersistenceError) as mismatch_exc:
        load_neural_model(wo_dir, model=target_untied, strict=True)
    assert mismatch_exc.value.code in {"ARCHITECTURE_MISMATCH", "SHARED_PARAMETER_MISMATCH"}


def test_section1_strict_loading_into_mismatched_explicit_model_rejected(tmp_path: Path) -> None:
    cat = lm.default_catalog()
    gcn_relu = cat.build(
        {
            "type": "neural.gcn",
            "in_channels": 8,
            "hidden_channels": [12],
            "out_channels": 4,
            "activation": "relu",
        }
    )
    gcn_tanh = cat.build(
        {
            "type": "neural.gcn",
            "in_channels": 8,
            "hidden_channels": [12],
            "out_channels": 4,
            "activation": "tanh",
        }
    )
    art = tmp_path / "gcn_relu"
    save_neural_model(gcn_relu, art, mode="complete")

    with pytest.raises(PersistenceError) as exc_info:
        load_neural_model(art, model=gcn_tanh, strict=True)
    assert exc_info.value.code == "ARCHITECTURE_MISMATCH"


def test_section1_direct_python_construction_gcn_and_encoder_head_complete_roundtrip(
    tmp_path: Path,
) -> None:
    from lambdamodels.models import GCN

    direct_gcn = GCN(in_channels=8, hidden_channels=[12], out_channels=4)
    cfg = direct_gcn.get_config()
    assert cfg["type"] == "neural.gcn"

    art = tmp_path / "direct_gcn"
    save_neural_model(direct_gcn, art, mode="complete")
    reloaded = load_neural_model(art)
    gx = torch.randn(5, 8)
    ge = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=torch.long)
    assert torch.allclose(direct_gcn.predict(gx, ge), reloaded.predict(gx, ge))

    eh = EncoderHeadModel(
        encoder=MLP(in_features=6, out_features=4, hidden=[8]),
        head=ClassificationHead(in_features=4, num_classes=3),
    )
    eh_art = tmp_path / "direct_eh"
    save_neural_model(eh, eh_art, mode="complete")
    eh_reloaded = load_neural_model(eh_art)
    x = torch.randn(4, 6)
    assert torch.allclose(eh.predict(x), eh_reloaded.predict(x))


def test_priority2_dropout_rate_mutation_changes_fingerprint() -> None:
    cat = lm.default_catalog()
    gcn = cat.build(
        {
            "type": "neural.gcn",
            "in_channels": 8,
            "hidden_channels": [16],
            "out_channels": 4,
            "dropout": 0.1,
        }
    )
    fp_before = architecture_fingerprint(gcn)
    gcn.dropouts[0].p = 0.5
    assert architecture_fingerprint(gcn) != fp_before
    with pytest.raises(ConfigurationError) as exc_info:
        gcn.get_config()
    assert exc_info.value.code == "STALE_CONFIGURATION"


def test_priority2_catalog_serializable_flags_are_honest() -> None:
    cat = lm.default_catalog()
    for cid in (
        "clustering.kmeans",
        "clustering.dbscan",
        "ot.fgw",
        "topology.superlevel_merge_tree",
        "uncertainty.empirical_null_calibrator",
        "preprocessing.standard_scaler",
    ):
        assert cat.describe(cid).serializable is False, cid

    for cid in (
        "neural.mlp",
        "neural.gcn",
        "classical.random_forest_classifier",
        "preprocessing.train_standardizer",
        "preprocessing.categorical_encoder",
        "uncertainty.conformal_interval",
    ):
        assert cat.describe(cid).serializable is True, cid


# ---------------------------------------------------------------------------
# Priority 3: Strict Learned-State Transfer with Remapping & Atomicity
# ---------------------------------------------------------------------------


def test_priority3_remapped_strict_missing_detects_uncovered_target_param() -> None:
    src = nn.Sequential()
    src.add_module("src", nn.Linear(4, 4, bias=False))
    dst = nn.Sequential()
    dst.add_module("dst", nn.Linear(4, 4, bias=True))
    orig_weight = dst.dst.weight.detach().clone()

    with pytest.raises(ContractError) as exc_info:
        transfer_weights(
            src,
            dst,
            include="src.*",
            remap={"src.": "dst."},
            strict_missing=True,
        )
    assert exc_info.value.code == "WEIGHT_TRANSFER_MISSING"
    assert "dst.bias" in str(exc_info.value)
    # Target must remain unmodified after strict failure
    assert torch.equal(dst.dst.weight, orig_weight)

    # Non-strict dry_run reports exact same missing key and makes zero modifications
    dry = transfer_weights(
        src,
        dst,
        include="src.*",
        remap={"src.": "dst."},
        strict_missing=False,
        dry_run=True,
    )
    assert dry.missing == ("dst.bias",)
    assert dry.transferred == ("dst.weight",)
    assert dry.modified is False
    assert torch.equal(dst.dst.weight, orig_weight)


def test_priority3_explicit_target_include_overrides_remapped_scope() -> None:
    src = nn.Sequential()
    src.add_module("src", nn.Linear(4, 4, bias=False))
    dst = nn.Sequential()
    dst.add_module("dst", nn.Linear(4, 4, bias=True))

    report = transfer_weights(
        src,
        dst,
        include="src.weight",
        target_include="dst.weight",
        remap={"src.": "dst."},
        strict_missing=True,
    )
    assert report.missing == ()
    assert report.transferred == ("dst.weight",)
    assert torch.allclose(dst.dst.weight, src.src.weight)


# ---------------------------------------------------------------------------
# Priority 4: Multi-Step Structural Transformation Correspondence
# ---------------------------------------------------------------------------


def test_priority4_consecutive_graph_node_and_edge_drops_compose_correspondence() -> None:
    x = np.arange(20, dtype=np.float64).reshape(10, 2)
    edge_index = np.array([[0, 1, 2, 3, 4, 5, 6, 7, 8], [1, 2, 3, 4, 5, 6, 7, 8, 9]], dtype=np.int64)
    g = GraphData(x=x, edge_index=edge_index)

    pipe = ComposeTransforms(
        [
            GraphNodeDrop(p=0.25, seed=11),
            GraphNodeDrop(p=0.25, seed=22),
            GraphEdgeDrop(p=0.2, seed=33),
        ]
    )
    res = pipe(g)

    assert res.original_data is g
    assert len(res.history_masks) == 3

    n_c2o = res.correspondence["node_current_to_original"]
    n_o2c = res.correspondence["node_original_to_current"]
    assert len(n_c2o) == res.data.num_nodes
    assert len(n_o2c) == 10
    assert np.array_equal(res.data.x, g.x[n_c2o])

    for cur_idx, orig_idx in enumerate(n_c2o):
        assert n_o2c[orig_idx] == cur_idx

    kept_mask = res.original_kept_node_mask()
    assert int(kept_mask.sum()) == res.data.num_nodes

    orig_labels = np.arange(10, dtype=np.int64)
    aligned_labels = res.align_node_mask_to_current(orig_labels)
    assert np.array_equal(aligned_labels, n_c2o)

    scattered = res.align_node_values_to_original(res.data.x, fill_value=-99.0)
    assert scattered.shape == g.x.shape
    assert np.array_equal(scattered[n_c2o], g.x[n_c2o])
    assert np.all(scattered[~kept_mask] == -99.0)

    e_c2o = res.correspondence["edge_current_to_original"]
    e_o2c = res.correspondence["edge_original_to_current"]
    assert len(e_c2o) == res.data.num_edges
    assert len(e_o2c) == g.num_edges
    for cur_e, orig_e in enumerate(e_c2o):
        assert e_o2c[orig_e] == cur_e


def test_section2_graph_data_validation_rejects_invalid_indices_and_shapes() -> None:
    # Negative, out-of-range, and float edge indices (NumPy & PyTorch)
    for bad_ei in (
        np.array([[-1, 0], [1, 2]], dtype=np.int64),
        np.array([[0, 1], [1, 4]], dtype=np.int64),
        np.array([[0.0, 1.0], [1.0, 2.0]], dtype=np.float32),
        np.array([0, 1, 2], dtype=np.int64),
    ):
        with pytest.raises(ValueError):
            GraphData(x=np.zeros((4, 2)), edge_index=bad_ei)

    with pytest.raises(ValueError):
        GraphData(x=torch.zeros((4, 2)), edge_index=torch.tensor([[-1, 0], [1, 2]]))
    with pytest.raises(ValueError):
        GraphData(x=torch.zeros((4, 2)), edge_index=torch.tensor([[0, 1], [1, 4]]))
    with pytest.raises(ValueError):
        GraphData(x=np.zeros((0, 2)), edge_index=np.array([[0], [0]], dtype=np.int64))

    # Mismatched pos, edge_attr, batch, node_ids, vector_features, masks
    valid_ei = np.array([[0, 1], [1, 2]], dtype=np.int64)
    with pytest.raises(ValueError):
        GraphData(x=np.zeros((4, 2)), edge_index=valid_ei, pos=np.zeros((3, 3)))
    with pytest.raises(ValueError):
        GraphData(x=np.zeros((4, 2)), edge_index=valid_ei, edge_attr=np.zeros((5, 1)))
    with pytest.raises(ValueError):
        GraphData(
            x=np.zeros((4, 2)), edge_index=valid_ei, batch=np.array([-1, 0, 0, 1], dtype=np.int64)
        )
    with pytest.raises(ValueError):
        GraphData(
            x=np.zeros((4, 2)),
            edge_index=valid_ei,
            masks={"node_feature_mask": np.zeros(10, dtype=bool)},
            mask_domains={"node_feature_mask": "node"},
        )
    # Undeclared mask domain rejected explicitly
    with pytest.raises(ValueError, match="mask_domains"):
        GraphData(
            x=np.zeros((4, 2)),
            edge_index=valid_ei,
            masks={"custom": np.zeros(4, dtype=bool)},
        )


def test_final_persistence_preserves_rng_on_save_load_and_failure(tmp_path: Path) -> None:
    import random

    cat = lm.default_catalog()
    model = cat.build({"type": "neural.mlp", "in_features": 4, "out_features": 2, "hidden": [8]})

    torch.manual_seed(9876)
    np.random.seed(9876)
    random.seed(9876)
    ref_t, ref_n, ref_p = torch.randn(5), np.random.rand(5), random.random()

    torch.manual_seed(9876)
    np.random.seed(9876)
    random.seed(9876)
    art = tmp_path / "rng_neutral"
    save_neural_model(model, art, mode="complete")
    _ = load_neural_model(art)
    assert torch.equal(ref_t, torch.randn(5))
    assert np.array_equal(ref_n, np.random.rand(5))
    assert ref_p == random.random()

    # RNG must also be preserved when pre-publish verification fails
    bad_model = cat.build(
        {"type": "neural.gcn", "in_channels": 4, "hidden_channels": [8], "out_channels": 2}
    )
    stale_cfg = bad_model.get_config()
    bad_model.activations[0] = nn.Tanh()

    torch.manual_seed(9876)
    np.random.seed(9876)
    random.seed(9876)
    with pytest.raises(PersistenceError):
        save_neural_model(bad_model, tmp_path / "rng_fail", mode="complete", config=stale_cfg)
    assert torch.equal(ref_t, torch.randn(5))
    assert np.array_equal(ref_n, np.random.rand(5))
    assert ref_p == random.random()


def test_final_dtype_policy_strict_restore_and_cast_and_versioned_manifests(tmp_path: Path) -> None:
    import json

    cat = lm.default_catalog()
    m64 = cat.build(
        {"type": "neural.mlp", "in_features": 4, "out_features": 2, "hidden": [8]}
    ).double()
    m32 = cat.build(
        {"type": "neural.mlp", "in_features": 4, "out_features": 2, "hidden": [8]}
    ).float()
    orig_w = m32.linears[0].weight.detach().clone()

    art = tmp_path / "m64"
    save_neural_model(m64, art, mode="complete")

    # 1. Default strict rejects float64 -> float32 without mutating target
    with pytest.raises(PersistenceError) as exc_info:
        load_neural_model(art, model=m32, strict=True)
    assert exc_info.value.code == "DTYPE_MISMATCH"
    assert torch.equal(m32.linears[0].weight, orig_w)

    # 2. Explicit restore upgrades target to float64 with exact weights
    load_neural_model(art, model=m32, dtype_policy="restore")
    assert all(p.dtype == torch.float64 for p in m32.parameters())
    assert torch.equal(m32.linears[0].weight, m64.linears[0].weight)

    # 3. Explicit cast converts into float32 target intentionally
    m32_cast = cat.build(
        {"type": "neural.mlp", "in_features": 4, "out_features": 2, "hidden": [8]}
    ).float()
    load_neural_model(art, model=m32_cast, dtype_policy="cast")
    assert all(p.dtype == torch.float32 for p in m32_cast.parameters())
    assert torch.allclose(m32_cast.linears[0].weight, m64.linears[0].weight.float())

    # 4. Manifest format v3 + arch-fp-v2, and explicit rejection of legacy v2 / v1
    mf_path = art / "manifest.json"
    mf = json.loads(mf_path.read_text(encoding="utf-8"))
    assert mf["format_version"] == "lambdamodels-artifact-v3"
    assert mf["architecture_fingerprint_version"] == "arch-fp-v2"

    # Simulate legacy v2 artifact with unversioned fingerprint
    mf_v2 = dict(mf, format_version="lambdamodels-artifact-v2", architecture_fingerprint_version=None)
    mf_path.write_text(json.dumps(mf_v2), encoding="utf-8")
    with pytest.raises(PersistenceError) as v2_exc:
        load_neural_model(art)
    assert v2_exc.value.code == "UNSUPPORTED_FINGERPRINT_VERSION"

    # Simulate legacy v1 artifact
    mf_v1 = {
        k: v
        for k, v in mf.items()
        if k
        not in {
            "artifact_kind",
            "files",
            "shared_tensors",
            "architecture_fingerprint",
            "architecture_fingerprint_version",
            "tensor_dtypes",
        }
    }
    mf_v1["format_version"] = "lambdamodels-artifact-v1"
    mf_path.write_text(json.dumps(mf_v1), encoding="utf-8")
    with pytest.raises(PersistenceError) as v1_exc:
        load_neural_model(art, strict=True)
    assert v1_exc.value.code == "UNSUPPORTED_LEGACY_FORMAT"


def test_final_graph_explicit_mask_domains_on_equal_node_edge_count_graph() -> None:
    from lambdamodels.transforms import MaskDomain

    # 5-node, 5-edge cycle graph (num_nodes == num_edges == 5) with arbitrary mask names
    g_np = GraphData(
        x=np.arange(10, dtype=np.float64).reshape(5, 2),
        edge_index=np.array([[0, 1, 2, 3, 4], [1, 2, 3, 4, 0]], dtype=np.int64),
        masks={
            "alpha": np.array([True, False, True, False, True]),
            "beta": np.array([10, 20, 30, 40, 50]),
            "gamma": np.array([True]),
        },
        mask_domains={
            "alpha": MaskDomain.NODE,
            "beta": MaskDomain.EDGE,
            "gamma": MaskDomain.GRAPH,
        },
    )
    res_np = ComposeTransforms([GraphNodeDrop(p=0.4, seed=1), GraphEdgeDrop(p=0.2, seed=2)])(g_np)
    assert len(res_np.data.masks["alpha"]) == res_np.data.num_nodes
    assert len(res_np.data.masks["beta"]) == res_np.data.num_edges
    assert len(res_np.data.masks["gamma"]) == 1
    assert np.array_equal(
        res_np.data.masks["alpha"],
        g_np.masks["alpha"][res_np.correspondence["node_current_to_original"]],
    )
    assert np.array_equal(
        res_np.data.masks["beta"],
        g_np.masks["beta"][res_np.correspondence["edge_current_to_original"]],
    )

    # PyTorch variant using with_mask()
    g_pt = (
        GraphData(
            x=torch.arange(10, dtype=torch.float32).reshape(5, 2),
            edge_index=torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 4, 0]], dtype=torch.long),
        )
        .with_mask("foo", torch.tensor([True, False, True, False, True]), domain=MaskDomain.NODE)
        .with_mask("bar", torch.tensor([1, 2, 3, 4, 5]), domain=MaskDomain.EDGE)
    )
    res_pt = ComposeTransforms([GraphNodeDrop(p=0.4, seed=1), GraphEdgeDrop(p=0.2, seed=2)])(g_pt)
    assert res_pt.data.masks["foo"].shape[0] == res_pt.data.num_nodes
    assert res_pt.data.masks["bar"].shape[0] == res_pt.data.num_edges


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_batched_empty_graphs_first_middle_last_all_and_composed(backend: str) -> None:
    """Verify preserve, drop, and retain_min_nodes policies when graphs in a batch become empty."""
    from lambdamodels.transforms import MaskDomain

    def _make_batched() -> GraphData:
        # 3 graphs: graph 0 (nodes 0,1), graph 1 (nodes 2,3), graph 2 (nodes 4,5)
        x = np.arange(12, dtype=np.float32).reshape(6, 2)
        ei = np.array([[0, 2, 4], [1, 3, 5]], dtype=np.int64)
        batch = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
        n_mask = np.array([True, False, True, False, True, False])
        e_mask = np.array([True, False, True])
        g_mask = np.array([True, False, True])
        g_ids = np.array([100, 200, 300], dtype=np.int64)
        if backend == "torch":
            return GraphData(
                x=torch.from_numpy(x),
                edge_index=torch.from_numpy(ei),
                batch=torch.from_numpy(batch),
                masks={"n": torch.from_numpy(n_mask), "e": torch.from_numpy(e_mask), "g": torch.from_numpy(g_mask)},
                mask_domains={"n": MaskDomain.NODE, "e": MaskDomain.EDGE, "g": MaskDomain.GRAPH},
                graph_ids=torch.from_numpy(g_ids),
            )
        return GraphData(
            x=x,
            edge_index=ei,
            batch=batch,
            masks={"n": n_mask, "e": e_mask, "g": g_mask},
            mask_domains={"n": MaskDomain.NODE, "e": MaskDomain.EDGE, "g": MaskDomain.GRAPH},
            graph_ids=g_ids,
        )

    # Helper to find a seed that empties a specific target graph (first=0, middle=1, last=2)
    g0 = _make_batched()
    found_targets: dict[int, int] = {}
    for seed in range(500):
        res = GraphNodeDrop(p=0.6, min_nodes=0, empty_graph_policy="preserve", seed=seed)(g0)
        empty = (
            res.correspondence["empty_graph_mask"].cpu().numpy()
            if backend == "torch"
            else res.correspondence["empty_graph_mask"]
        )
        for target_gid in (0, 1, 2):
            if target_gid not in found_targets and empty[target_gid] and not empty.all():
                found_targets[target_gid] = seed
        if len(found_targets) == 3:
            break
    assert len(found_targets) == 3

    # 1. Removal of first (0), intermediate (1), and last (2) graph under "preserve" and "drop"
    for target_gid, seed in found_targets.items():
        res_pres = GraphNodeDrop(p=0.6, min_nodes=0, empty_graph_policy="preserve", seed=seed)(g0)
        assert res_pres.data.num_graphs == 3
        assert len(res_pres.data.masks["g"]) == 3
        assert len(res_pres.data.masks["n"]) == res_pres.data.num_nodes
        assert len(res_pres.data.masks["e"]) == res_pres.data.num_edges
        assert len(res_pres.data.graph_ids) == 3

        res_drop = GraphNodeDrop(p=0.6, min_nodes=0, empty_graph_policy="drop", seed=seed)(g0)
        g2o = (
            res_drop.correspondence["graph_current_to_original"].cpu().numpy()
            if backend == "torch"
            else res_drop.correspondence["graph_current_to_original"]
        )
        o2g = (
            res_drop.correspondence["graph_original_to_current"].cpu().numpy()
            if backend == "torch"
            else res_drop.correspondence["graph_original_to_current"]
        )
        assert o2g[target_gid] == -1
        assert res_drop.data.num_graphs == len(g2o)
        assert len(res_drop.data.masks["g"]) == res_drop.data.num_graphs
        assert len(res_drop.data.graph_ids) == res_drop.data.num_graphs
        # Surviving batch indices are contiguously re-indexed in [0, new_num_graphs)
        b_arr = (
            res_drop.data.batch.cpu().numpy() if backend == "torch" else res_drop.data.batch
        )
        assert set(b_arr.tolist()) == set(range(res_drop.data.num_graphs))
        # Graph mask and graph_ids align with surviving original graphs
        g_orig = g0.masks["g"].cpu().numpy() if backend == "torch" else g0.masks["g"]
        g_cur = res_drop.data.masks["g"].cpu().numpy() if backend == "torch" else res_drop.data.masks["g"]
        assert np.array_equal(g_cur, g_orig[g2o])

    # 2. Removal of ALL nodes (p=1.0, min_nodes=0)
    res_all_pres = GraphNodeDrop(p=1.0, min_nodes=0, empty_graph_policy="preserve", seed=0)(g0)
    assert res_all_pres.data.num_nodes == 0
    assert res_all_pres.data.num_graphs == 3
    assert len(res_all_pres.data.masks["g"]) == 3

    res_all_drop = GraphNodeDrop(p=1.0, min_nodes=0, empty_graph_policy="drop", seed=0)(g0)
    assert res_all_drop.data.num_nodes == 0
    assert res_all_drop.data.num_graphs == 0
    assert len(res_all_drop.data.masks["g"]) == 0
    assert len(res_all_drop.data.graph_ids) == 0

    # 3. retain_min_nodes guarantees every graph retains at least 1 node even at p=1.0
    res_retain = GraphNodeDrop(p=1.0, min_nodes=1, empty_graph_policy="retain_min_nodes", seed=0)(g0)
    assert res_retain.data.num_nodes == 3
    assert res_retain.data.num_graphs == 3
    empty_ret = (
        res_retain.correspondence["empty_graph_mask"].cpu().numpy()
        if backend == "torch"
        else res_retain.correspondence["empty_graph_mask"]
    )
    assert not empty_ret.any()

    # 4. Multiple composed drops preserve transitive graph correspondence
    pipe = ComposeTransforms(
        [
            GraphNodeDrop(p=0.5, min_nodes=0, empty_graph_policy="drop", seed=found_targets[2]),
            GraphNodeDrop(p=0.5, min_nodes=0, empty_graph_policy="drop", seed=7),
            GraphEdgeDrop(p=0.5, seed=9),
        ]
    )
    res_comp = pipe(g0)
    g2o_c = (
        res_comp.correspondence["graph_current_to_original"].cpu().numpy()
        if backend == "torch"
        else res_comp.correspondence["graph_current_to_original"]
    )
    o2g_c = (
        res_comp.correspondence["graph_original_to_current"].cpu().numpy()
        if backend == "torch"
        else res_comp.correspondence["graph_original_to_current"]
    )
    assert res_comp.data.num_graphs == len(g2o_c)
    assert len(res_comp.data.masks["g"]) == res_comp.data.num_graphs
    for cur_i, orig_i in enumerate(g2o_c):
        assert o2g_c[orig_i] == cur_i


def test_section2_graph_node_mask_followed_by_node_drop_aligns_masks_and_degenerate_cases() -> None:
    from lambdamodels.transforms import GraphNodeMask

    # NumPy batched graph
    g_np = GraphData(
        x=np.arange(20, dtype=np.float64).reshape(10, 2),
        edge_index=np.array([[0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 6]], dtype=np.int64),
        batch=np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=np.int64),
    )
    res_np = ComposeTransforms([GraphNodeMask(p=0.5, seed=1), GraphNodeDrop(p=0.4, seed=2)])(g_np)
    assert res_np.data.masks["node_feature_mask"].shape[0] == res_np.data.num_nodes
    c2o = res_np.correspondence["node_current_to_original"]
    orig_mask = res_np.history_masks[0]["masks"]["node_feature_mask"]
    assert np.array_equal(res_np.data.masks["node_feature_mask"], orig_mask[c2o])
    assert len(res_np.history_masks) == 2

    # PyTorch batched graph
    g_pt = GraphData(
        x=torch.arange(20, dtype=torch.float32).reshape(10, 2),
        edge_index=torch.tensor([[0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 6]], dtype=torch.long),
        batch=torch.tensor([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=torch.long),
    )
    res_pt = ComposeTransforms([GraphNodeMask(p=0.5, seed=1), GraphNodeDrop(p=0.4, seed=2)])(g_pt)
    assert res_pt.data.masks["node_feature_mask"].shape[0] == res_pt.data.num_nodes
    c2o_pt = res_pt.correspondence["node_current_to_original"]
    assert torch.equal(
        res_pt.data.masks["node_feature_mask"],
        res_pt.history_masks[0]["masks"]["node_feature_mask"][c2o_pt],
    )

    # Empty graph & disconnected graph
    empty = GraphData(x=np.zeros((0, 3)), edge_index=np.zeros((2, 0), dtype=np.int64))
    empty_res = ComposeTransforms(
        [GraphNodeMask(p=0.5, seed=1), GraphNodeDrop(p=0.5, seed=2), GraphEdgeDrop(p=0.5, seed=3)]
    )(empty)
    assert empty_res.data.num_nodes == 0 and empty_res.data.num_edges == 0

    disc = GraphData(x=np.zeros((5, 3)), edge_index=np.zeros((2, 0), dtype=np.int64))
    disc_res = ComposeTransforms([GraphNodeMask(p=0.5, seed=1), GraphNodeDrop(p=0.4, seed=2)])(disc)
    assert disc_res.data.num_edges == 0
    assert disc_res.data.masks["node_feature_mask"].shape[0] == disc_res.data.num_nodes


# ---------------------------------------------------------------------------
# Priority 5: Randomness Propagation & No Broad TypeError Retry
# ---------------------------------------------------------------------------


def test_priority5_internal_type_error_not_swallowed_or_retried() -> None:
    calls = 0

    def buggy_transform(x: Any) -> Any:
        nonlocal calls
        calls += 1
        raise TypeError("internal transform bug")

    with pytest.raises(TypeError, match="internal transform bug"):
        ComposeTransforms([buggy_transform])(np.zeros(4))
    assert calls == 1

    calls = 0
    with pytest.raises(TypeError, match="internal transform bug"):
        RandomApply(buggy_transform, p=1.0, seed=0)(np.zeros(4))
    assert calls == 1

    calls = 0
    with pytest.raises(TypeError, match="internal transform bug"):
        RandomChoice([buggy_transform], seed=0)(np.zeros(4))
    assert calls == 1


def test_priority5_torch_generator_propagation_and_invalid_generator_rejection() -> None:
    coords = torch.randn(6, 3)
    out1 = RandomApply(RandomRotation3D(), p=1.0)(
        coords, generator=torch.Generator().manual_seed(123)
    )
    out2 = RandomApply(RandomRotation3D(), p=1.0)(
        coords, generator=torch.Generator().manual_seed(123)
    )
    assert torch.allclose(out1, out2)

    with pytest.raises(TypeError, match="Unsupported generator type"):
        ComposeTransforms([RandomRotation3D()])(coords, generator="not-a-generator")


# ---------------------------------------------------------------------------
# Independent Interoperability: Native PyTorch Modules & Clean Protocols
# ---------------------------------------------------------------------------


def test_native_pytorch_module_interoperability_and_protocols(tmp_path: Path) -> None:
    seq = nn.Sequential(nn.Linear(6, 12), nn.ReLU(), nn.Linear(12, 3))
    assert isinstance(seq, NativeNeuralModuleProtocol)

    assert count_parameters(seq) == 6 * 12 + 12 + 12 * 3 + 3
    frozen_names = freeze_parameters(seq, "0")
    assert set(frozen_names) == {"0.weight", "0.bias"}
    summary = parameter_summary(seq)
    assert summary["frozen"] == 6 * 12 + 12
    assert summary["trainable"] == 12 * 3 + 3

    unfreeze_parameters(seq, "0")
    groups = select_parameter_groups(seq, {"layer0": "0", "layer2": "2"})
    assert set(groups.keys()) == {"layer0", "layer2"}

    x = torch.randn(4, 6)
    y = predict_module(seq, x)
    assert y.shape == (4, 3)

    save_neural_model(seq, tmp_path / "native_seq", mode="weights_only")
    seq_clone = nn.Sequential(nn.Linear(6, 12), nn.ReLU(), nn.Linear(12, 3))
    load_neural_model(tmp_path / "native_seq", model=seq_clone)
    assert torch.allclose(predict_module(seq, x), predict_module(seq_clone, x))


def test_classifier_vs_probabilistic_classifier_protocol() -> None:
    svc_no_prob = SklearnEstimator("svc", {"probability": False})
    svc_prob = SklearnEstimator("svc", {"probability": True})

    assert isinstance(svc_no_prob, ClassifierProtocol)
    assert not hasattr(svc_no_prob, "predict_proba")
    assert isinstance(svc_prob, ProbabilisticClassifierProtocol)
    assert hasattr(svc_prob, "predict_proba")


def test_end_to_end_encoder_head_transfer_and_persistence(tmp_path: Path) -> None:
    encoder = MLP(in_features=8, out_features=6, hidden=[12])
    head = ClassificationHead(in_features=6, num_classes=3)
    model = EncoderHeadModel(encoder=encoder, head=head)
    model.freeze("encoder")

    opt = torch.optim.SGD(model.trainable_parameters(), lr=0.05)
    x = torch.randn(5, 8)
    y = torch.tensor([0, 1, 2, 0, 1])
    enc_before = encoder.linears[0].weight.detach().clone()

    loss = nn.functional.cross_entropy(model(x), y)
    loss.backward()
    opt.step()

    # Frozen encoder did not change; head did
    assert torch.equal(encoder.linears[0].weight, enc_before)

    # Save weights_only and transfer encoder into a fresh downstream model
    save_neural_model(model, tmp_path / "enc_head", mode="weights_only")
    downstream = EncoderHeadModel(
        encoder=MLP(in_features=8, out_features=6, hidden=[12]),
        head=ClassificationHead(in_features=6, num_classes=5),
    )
    rep = transfer_weights(model, downstream, include="encoder.*", strict_missing=True)
    assert rep.missing == ()
    assert len(rep.transferred) > 0
