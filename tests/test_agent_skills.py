"""Automated verification of repository-local agent skills, AGENTS.md routing, and contribution dry-run."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import torch
from torch import nn

from lambdamodels.config.schema import schema_from_callable
from lambdamodels.core import (
    BackendKind,
    CapabilityProfile,
    ConfigurationError,
    LearningMechanism,
    ModelFamily,
)
from lambdamodels.models import NeuralModel
from lambdamodels.persistence import load_neural_model, save_neural_model
from lambdamodels.registry import ComponentCatalog, ComponentDescriptor

REPO_ROOT = Path(__file__).resolve().parents[1]
SKILLS_DIR = REPO_ROOT / ".agents" / "skills"

EXPECTED_SKILLS = (
    "create-neural-model",
    "create-classical-estimator",
    "create-clustering-algorithm",
    "create-distance-operator",
    "create-activation",
    "create-normalization",
    "create-pooling",
    "create-transformation",
    "create-preprocessor",
    "register-component",
    "implement-serialization",
    "scientific-conformance",
    "review-component",
)


def test_all_expected_agent_skills_exist_with_valid_frontmatter_and_routing() -> None:
    agents_md = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")

    for skill_name in EXPECTED_SKILLS:
        skill_file = SKILLS_DIR / skill_name / "SKILL.md"
        assert skill_file.is_file(), f"Missing skill file: {skill_file}"
        text = skill_file.read_text(encoding="utf-8")
        assert text.startswith("---\n"), f"{skill_file} missing YAML frontmatter"
        assert f"name: {skill_name}\n" in text, f"{skill_file} name mismatch"
        assert "description:" in text, f"{skill_file} missing description"
        rel_ref = f".agents/skills/{skill_name}/SKILL.md"
        assert rel_ref in agents_md, f"AGENTS.md missing routing reference to {rel_ref}"

        # Every referenced repository path under src/ or tools/ must actually exist
        for ref_path in re.findall(r"`((?:src|tools|tests|docs)/[A-Za-z0-9_./-]+)`", text):
            if "<" in ref_path or "*" in ref_path:
                continue
            target = REPO_ROOT / ref_path.rstrip("/")
            assert target.exists(), f"{skill_file} references non-existent path {ref_path!r}"


def test_agent_contribution_dry_run_custom_neural_model(tmp_path: Path) -> None:
    """Dry-run the documented contribution workflow for a new neural component."""

    class _DryRunScaleMLP(NeuralModel):
        def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
            super().__init__()
            if isinstance(in_features, bool) or not isinstance(in_features, int) or in_features < 1:
                raise ConfigurationError("in_features must be a positive int.")
            if (
                isinstance(out_features, bool)
                or not isinstance(out_features, int)
                or out_features < 1
            ):
                raise ConfigurationError("out_features must be a positive int.")
            if not isinstance(bias, bool):
                raise ConfigurationError("bias must be a bool.")
            self.linear = nn.Linear(in_features, out_features, bias=bias)
            self.act = nn.ReLU()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.act(self.linear(x))

    catalog = ComponentCatalog()
    catalog.register(
        ComponentDescriptor(
            id="neural.dry_run_scale_mlp",
            name="DryRunScaleMLP",
            description="Dry-run verification model.",
            category="model",
            family=ModelFamily.DENSE,
            backend=BackendKind.PYTORCH,
            learning_mechanism=LearningMechanism.GRADIENT_BASED,
            target=_DryRunScaleMLP,
            config_schema=schema_from_callable(_DryRunScaleMLP),
            optional_dependencies=("torch",),
            capabilities=CapabilityProfile(
                differentiable=True, supports_forward=True, supports_predict=True, stateful=True
            ),
            serializable=True,
        )
    )

    # 1. Invalid types rejected statically
    try:
        catalog.validate({"type": "neural.dry_run_scale_mlp", "in_features": 4, "out_features": 2, "bias": "false"})
        raise AssertionError("Expected ConfigurationError for bias='false'")
    except ConfigurationError as exc:
        assert exc.code == "INVALID_PARAMETER_TYPE"

    # 2. Valid build, forward, predict, and persistence round-trip
    model = catalog.build({"type": "neural.dry_run_scale_mlp", "in_features": 4, "out_features": 2})
    x = torch.randn(3, 4)
    y = model.predict(x)
    assert y.shape == (3, 2)
    assert torch.isfinite(y).all()

    save_neural_model(model, tmp_path / "dry_run", mode="weights_only")
    reloaded = catalog.build({"type": "neural.dry_run_scale_mlp", "in_features": 4, "out_features": 2})
    load_neural_model(tmp_path / "dry_run", model=reloaded)
    assert torch.allclose(model.predict(x), reloaded.predict(x))


def test_agent_contribution_dry_run_activation_distance_and_clustering() -> None:
    """Dry-run contribution workflows for custom activation, distance, and clustering components."""
    import numpy as np

    from lambdamodels.activations.base import Activation
    from lambdamodels.clustering.base import ClusteringResult
    from lambdamodels.models import architecture_fingerprint

    # 1. Custom Activation
    class _DryRunScaledTanh(Activation):
        def __init__(self, scale: float = 1.0, name: str | None = None) -> None:
            super().__init__(name=name)
            if isinstance(scale, bool) or not isinstance(scale, (int, float)) or float(scale) <= 0:
                raise ValueError("scale must be a positive real number.")
            self.scale = float(scale)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.scale * torch.tanh(x)

        def extra_repr(self) -> str:
            return f"scale={self.scale}, name={self.name!r}"

    # 2. Custom Distance Operator
    class _DryRunWeightedL2(nn.Module):
        def __init__(self, weight: float = 1.0) -> None:
            super().__init__()
            if isinstance(weight, bool) or not isinstance(weight, (int, float)) or float(weight) <= 0:
                raise ValueError("weight must be positive.")
            self.weight = float(weight)

        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return self.weight * torch.linalg.vector_norm(x - y, dim=-1)

    # 3. Custom Clustering Algorithm
    class _DryRunSignClusterer:
        def __init__(self, threshold: float = 0.0) -> None:
            self.threshold = float(threshold)

        def cluster(self, features: Any) -> ClusteringResult:
            arr = np.asarray(features, dtype=np.float64)
            labels = (arr[:, 0] >= self.threshold).astype(np.int64)
            return ClusteringResult(
                labels=labels,
                n_clusters=len(set(labels.tolist())),
                noise_count=0,
                noise_fraction=0.0,
                diagnostics={"algorithm": "dry_run_sign"},
            )

    catalog = ComponentCatalog()
    catalog.register(
        ComponentDescriptor(
            id="activation.dry_run_scaled_tanh",
            name="DryRunScaledTanh",
            description="Scaled tanh activation.",
            category="activation",
            family=ModelFamily.ACTIVATION,
            backend=BackendKind.PYTORCH,
            learning_mechanism=LearningMechanism.STATELESS,
            target=_DryRunScaledTanh,
            config_schema=schema_from_callable(_DryRunScaledTanh),
            optional_dependencies=("torch",),
            capabilities=CapabilityProfile(differentiable=True, supports_forward=True),
            input_contract="torch.Tensor (*)",
            output_contract="torch.Tensor (*)",
        )
    )
    catalog.register(
        ComponentDescriptor(
            id="distance.dry_run_weighted_l2",
            name="DryRunWeightedL2",
            description="Weighted L2 distance.",
            category="distance",
            family=ModelFamily.DISTANCE,
            backend=BackendKind.PYTORCH,
            learning_mechanism=LearningMechanism.STATELESS,
            target=_DryRunWeightedL2,
            config_schema=schema_from_callable(_DryRunWeightedL2),
            optional_dependencies=("torch",),
            capabilities=CapabilityProfile(differentiable=True, supports_forward=True),
            input_contract="Two tensors (..., D)",
            output_contract="Non-negative tensor (...)",
        )
    )
    catalog.register(
        ComponentDescriptor(
            id="clustering.dry_run_sign",
            name="DryRunSignClusterer",
            description="Threshold-based sign clusterer.",
            category="clustering",
            family=ModelFamily.CLUSTERING,
            backend=BackendKind.NUMPY,
            learning_mechanism=LearningMechanism.UNSUPERVISED_FITTING,
            target=_DryRunSignClusterer,
            config_schema=schema_from_callable(_DryRunSignClusterer),
            capabilities=CapabilityProfile(supports_cluster=True),
            input_contract="2D array (N, F)",
            output_contract="ClusteringResult",
            serializable=False,
        )
    )

    # Activation checks: fingerprint distinguishes scale, gradients flow
    a1 = catalog.build({"type": "activation.dry_run_scaled_tanh", "scale": 1.0})
    a2 = catalog.build({"type": "activation.dry_run_scaled_tanh", "scale": 2.0})
    assert architecture_fingerprint(a1) != architecture_fingerprint(a2)
    x = torch.randn(4, 3, requires_grad=True)
    a1(x).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    # Distance checks: non-negativity, identity, symmetry, triangle inequality
    dist = catalog.build({"type": "distance.dry_run_weighted_l2", "weight": 1.5})
    u, v, w = torch.randn(5, 4), torch.randn(5, 4), torch.randn(5, 4)
    assert torch.allclose(dist(u, u), torch.zeros(5), atol=1e-6)
    assert torch.allclose(dist(u, v), dist(v, u), atol=1e-6)
    assert (dist(u, w) <= dist(u, v) + dist(v, w) + 1e-5).all()

    # Clustering checks: normalized ClusteringResult & honest serializable=False
    assert catalog.describe("clustering.dry_run_sign").serializable is False
    cl = catalog.build({"type": "clustering.dry_run_sign", "threshold": 0.0})
    res = cl.cluster(np.array([[-1.0, 0.0], [2.0, 0.0]]))
    assert isinstance(res, ClusteringResult)
    assert res.labels.tolist() == [0, 1]


def test_all_builtin_descriptors_have_complete_io_contracts() -> None:
    import lambdamodels as lm

    for desc in lm.default_catalog().list():
        assert desc.input_contract.strip(), f"{desc.id} missing input_contract"
        assert desc.output_contract.strip(), f"{desc.id} missing output_contract"
