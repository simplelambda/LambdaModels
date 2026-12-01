"""Metadata-only built-in component registrations for LambdaModels.

No heavy optional backend (PyTorch, scikit-learn, SciPy, POT, boosting libraries)
is imported when registering descriptors.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from lambdamodels.core.capabilities import (
    BackendKind,
    CapabilityProfile,
    LearningMechanism,
    ModelFamily,
)
from lambdamodels.registry.descriptor import ComponentDescriptor, ScientificReference

if TYPE_CHECKING:
    from lambdamodels.registry.catalog import ComponentCatalog

_NEURAL_CAP = CapabilityProfile(
    differentiable=True,
    supports_forward=True,
    supports_predict=True,
    supports_gpu=True,
    stateful=True,
)
_NEURAL_OP_CAP = CapabilityProfile(
    differentiable=True,
    supports_forward=True,
    supports_gpu=True,
)
_CLASSICAL_CLF_CAP = CapabilityProfile(
    differentiable=False,
    supports_fit=True,
    supports_predict=True,
    supports_predict_proba=True,
    supports_sample_weight=True,
    stateful=True,
)
_CLASSICAL_REG_CAP = CapabilityProfile(
    differentiable=False,
    supports_fit=True,
    supports_predict=True,
    supports_sample_weight=True,
    stateful=True,
)
_PREPROC_CAP = CapabilityProfile(
    differentiable=False,
    supports_fit=True,
    supports_transform=True,
    stateful=True,
)


def register_builtins(catalog: ComponentCatalog) -> None:
    """Populate ``catalog`` with all built-in LambdaModels descriptors."""
    _register_activations(catalog)
    _register_normalizations(catalog)
    _register_pooling(catalog)
    _register_encodings_and_reg(catalog)
    _register_distances_kernels_similarities(catalog)
    _register_neural_models(catalog)
    _register_classical_models(catalog)
    _register_clustering(catalog)
    _register_optimal_transport(catalog)
    _register_preprocessing(catalog)
    _register_topology_and_uncertainty(catalog)
    _enrich_descriptor_metadata(catalog)


_FAMILY_IO_CONTRACTS: dict[ModelFamily, tuple[str, str]] = {
    ModelFamily.ACTIVATION: (
        "torch.Tensor of arbitrary shape (*).",
        "torch.Tensor of matching shape (*) (gated activations halve the gated axis).",
    ),
    ModelFamily.NORMALIZATION: (
        "torch.Tensor matching normalized feature/channel dimensions.",
        "Normalized torch.Tensor of identical shape.",
    ),
    ModelFamily.POOLING: (
        "Dense tensor (B, N, D) with optional boolean mask (B, N), or sparse (N, D) + batch (N,).",
        "Pooled tensor (B, D_out) or (num_graphs, D_out).",
    ),
    ModelFamily.ENCODING: (
        "torch.Tensor of positions, coordinates, or token embeddings.",
        "Encoded torch.Tensor with positional/Fourier features applied.",
    ),
    ModelFamily.REGULARIZATION: (
        "torch.Tensor of arbitrary shape (*).",
        "Regularized torch.Tensor of matching shape (*); identity in eval mode.",
    ),
    ModelFamily.DISTANCE: (
        "Two tensors x, y of shape (..., D) (or pairwise batch matrices).",
        "Non-negative dissimilarity tensor of shape (...).",
    ),
    ModelFamily.KERNEL: (
        "Two tensors x, y of shape (..., D) (or single x for Gram matrix).",
        "Kernel evaluation tensor.",
    ),
    ModelFamily.SIMILARITY: (
        "Two tensors x, y of shape (..., D).",
        "Similarity score tensor of shape (...).",
    ),
    ModelFamily.DENSE: (
        "torch.Tensor of shape (..., in_features).",
        "torch.Tensor of shape (..., out_features).",
    ),
    ModelFamily.TABULAR: (
        "Tabular feature tensor (B, num_features) (and optional categorical indices).",
        "torch.Tensor of shape (B, out_features).",
    ),
    ModelFamily.GRAPH: (
        "Node features x (N, in_channels) and COO edge_index (2, E) with optional edge_attr/batch.",
        "Node embeddings (N, out_channels) or graph-level embeddings (G, out_channels).",
    ),
    ModelFamily.EQUIVARIANT: (
        "Node scalar/vector features, 3D coordinates pos (N, 3), and COO edge_index (2, E).",
        "Equivariant/invariant scalar and/or vector predictions per node or graph.",
    ),
    ModelFamily.VISION: (
        "4D image tensor (B, in_channels, H, W).",
        "Class logits (B, out_channels) or spatial feature map(s) depending on architecture.",
    ),
    ModelFamily.SEQUENCE: (
        "3D sequence tensor (B, T, in_features) with optional padding mask/lengths.",
        "Sequence or pooled output tensor depending on configured output mode.",
    ),
    ModelFamily.SETS: (
        "3D set tensor (B, N, in_features) with optional boolean mask (B, N).",
        "Permutation-invariant (B, out_features) or equivariant (B, N, out_features) tensor.",
    ),
    ModelFamily.DIFFERENTIABLE_TREES: (
        "Tabular feature tensor (B, in_features).",
        "Differentiable tree ensemble output tensor (B, out_features).",
    ),
    ModelFamily.HEAD: (
        "Encoded representation tensor (..., in_features).",
        "Task-specific prediction or projection tensor (..., out_features).",
    ),
    ModelFamily.COMPOSITION: (
        "Inputs matching the composed child encoder/backbone/head modules.",
        "Structured or tensor output produced by the composed submodules.",
    ),
    ModelFamily.GENERATIVE: (
        "Data tensor (B, *) (and timestep/conditioning inputs for diffusion).",
        "Reconstructed tensor, latent parameters, or denoised/sampled outputs.",
    ),
    ModelFamily.SCIENTIFIC: (
        "Coordinate, function-grid, or trajectory tensors matching the operator signature.",
        "Predicted field, operator evaluation, or integrated state tensor.",
    ),
    ModelFamily.CLASSICAL: (
        "2D array-like X (N, F) and 1D/2D target y for fit(); 2D X for predict().",
        "1D/2D numpy.ndarray predictions (and class probabilities when predict_proba is supported).",
    ),
    ModelFamily.CLUSTERING: (
        "2D feature matrix (N, F) or precomputed symmetric distance matrix (N, N).",
        "ClusteringResult with normalized integer labels (-1 for noise) and diagnostics.",
    ),
    ModelFamily.OPTIMAL_TRANSPORT: (
        "Two StructuredMeasure objects (feature matrix, structure matrix, probability weights).",
        "FGWResult (distance + transport plan) or FGWBarycenterResult.",
    ),
    ModelFamily.PREPROCESSING: (
        "2D array-like feature matrix X (N, F) (fit strictly on training split).",
        "Transformed feature matrix of shape (N, F_out).",
    ),
    ModelFamily.TOPOLOGY: (
        "Vertex scalar values (N,) and undirected graph adjacency/edge list.",
        "MergeTree filtration or RegionSelection of persistence-stable regions.",
    ),
    ModelFamily.UNCERTAINTY: (
        "Model logits, regression residuals, or exchangeable calibration/test scores.",
        "Calibrated probabilities, conformal prediction intervals, or CalibrationResult.",
    ),
}

_KNOWN_REFERENCES: dict[str, tuple[ScientificReference, ...]] = {
    "activation.entmax15": (ScientificReference("Peters et al., Sparse Sequence-to-Sequence Models", 2019),),
    "activation.entmoid15": (ScientificReference("Peters et al., Sparse Sequence-to-Sequence Models", 2019),),
    "activation.sine": (ScientificReference("Sitzmann et al., Implicit Neural Representations with Periodic Activation Functions", 2020),),
    "activation.snake": (ScientificReference("Ziyin et al., Neural Networks Fail to Learn Periodic Functions and How to Fix It", 2020),),
    "activation.swiglu": (ScientificReference("Shazeer, GLU Variants Improve Transformer", 2020),),
    "activation.geglu": (ScientificReference("Shazeer, GLU Variants Improve Transformer", 2020),),
    "activation.reglu": (ScientificReference("Shazeer, GLU Variants Improve Transformer", 2020),),
    "activation.squareplus": (ScientificReference("Barron, Squareplus: A Softplus-Like Algebraic Rectifier", 2021),),
    "normalization.rms_norm": (ScientificReference("Zhang & Sennrich, Root Mean Square Layer Normalization", 2019),),
    "normalization.scale_norm": (ScientificReference("Nguyen & Salazar, Transformers without Tears", 2019),),
    "encoding.sinusoidal": (ScientificReference("Vaswani et al., Attention Is All You Need", 2017),),
    "encoding.rotary": (ScientificReference("Su et al., RoFormer: Enhanced Transformer with Rotary Position Embedding", 2021),),
    "encoding.fourier_feature": (ScientificReference("Tancik et al., Fourier Features Let Networks Learn High Frequency Functions", 2020),),
    "neural.gcn": (ScientificReference("Kipf & Welling, Semi-Supervised Classification with Graph Convolutional Networks", 2017),),
    "neural.gat": (ScientificReference("Veličković et al., Graph Attention Networks", 2018),),
    "neural.gatv2": (ScientificReference("Brody et al., How Attentive are Graph Attention Networks?", 2022),),
    "neural.gin": (ScientificReference("Xu et al., How Powerful are Graph Neural Networks?", 2019),),
    "neural.gine": (ScientificReference("Hu et al., Strategies for Pre-training Graph Neural Networks", 2020),),
    "neural.graphsage": (ScientificReference("Hamilton et al., Inductive Representation Learning on Large Graphs", 2017),),
    "neural.nnconv": (ScientificReference("Gilmer et al., Neural Message Passing for Quantum Chemistry", 2017),),
    "neural.pna": (ScientificReference("Corso et al., Principal Neighbourhood Aggregation for Graph Nets", 2020),),
    "neural.relational_gcn": (ScientificReference("Schlichtkrull et al., Modeling Relational Data with Graph Convolutional Networks", 2018),),
    "neural.egnn": (ScientificReference("Satorras et al., E(n) Equivariant Graph Neural Networks", 2021),),
    "neural.gvp": (ScientificReference("Jing et al., Learning from Protein Structure with Geometric Vector Perceptrons", 2021),),
    "neural.gvp_gnn": (ScientificReference("Jing et al., Learning from Protein Structure with Geometric Vector Perceptrons", 2021),),
    "neural.painn": (ScientificReference("Schütt et al., Equivariant message passing for the prediction of tensorial properties", 2021),),
    "neural.tfn": (ScientificReference("Thomas et al., Tensor Field Networks", 2018),),
    "neural.schnet": (ScientificReference("Schütt et al., SchNet: A continuous-filter convolutional neural network", 2017),),
    "neural.dimenet": (ScientificReference("Gasteiger et al., Directional Message Passing for Molecular Graphs", 2020),),
    "neural.resnet2d": (ScientificReference("He et al., Deep Residual Learning for Image Recognition", 2016),),
    "neural.unet2d": (ScientificReference("Ronneberger et al., U-Net: Convolutional Networks for Biomedical Image Segmentation", 2015),),
    "neural.convnext2d": (ScientificReference("Liu et al., A ConvNet for the 2020s", 2022),),
    "neural.mobilenetv2": (ScientificReference("Sandler et al., MobileNetV2: Inverted Residuals and Linear Bottlenecks", 2018),),
    "neural.vit2d": (ScientificReference("Dosovitskiy et al., An Image is Worth 16x16 Words", 2021),),
    "neural.fpn2d": (ScientificReference("Lin et al., Feature Pyramid Networks for Object Detection", 2017),),
    "neural.deepsets": (ScientificReference("Zaheer et al., Deep Sets", 2017),),
    "neural.set_transformer": (ScientificReference("Lee et al., Set Transformer", 2019),),
    "neural.ft_transformer": (ScientificReference("Gorishniy et al., Revisiting Deep Learning Models for Tabular Data", 2021),),
    "neural.tabnet": (ScientificReference("Arik & Pfister, TabNet: Attentive Interpretable Tabular Learning", 2021),),
    "neural.deepfm": (ScientificReference("Guo et al., DeepFM: A Factorization-Machine based Neural Network", 2017),),
    "neural.autoint": (ScientificReference("Song et al., AutoInt: Automatic Feature Interaction Learning", 2019),),
    "neural.saint": (ScientificReference("Somepalli et al., SAINT: Improved Neural Networks for Tabular Data", 2021),),
    "neural.node": (ScientificReference("Popov et al., Neural Oblivious Decision Ensembles for Deep Learning on Tabular Data", 2020),),
    "neural.siren": (ScientificReference("Sitzmann et al., Implicit Neural Representations with Periodic Activation Functions", 2020),),
    "neural.deeponet": (ScientificReference("Lu et al., Learning nonlinear operators via DeepONet", 2021),),
    "neural.fno1d": (ScientificReference("Li et al., Fourier Neural Operator for Parametric Partial Differential Equations", 2021),),
    "neural.neural_ode": (ScientificReference("Chen et al., Neural Ordinary Differential Equations", 2018),),
    "neural.neural_cde": (ScientificReference("Kidger et al., Neural Controlled Differential Equations for Irregular Time Series", 2020),),
    "neural.vae": (ScientificReference("Kingma & Welling, Auto-Encoding Variational Bayes", 2014),),
    "neural.gaussian_diffusion": (ScientificReference("Ho et al., Denoising Diffusion Probabilistic Models", 2020),),
    "neural.vq_vae": (ScientificReference("van den Oord et al., Neural Discrete Representation Learning", 2017),),
    "uncertainty.temperature_scaler": (ScientificReference("Guo et al., On Calibration of Modern Neural Networks", 2017),),
    "uncertainty.conformal_interval": (ScientificReference("Lei et al., Distribution-Free Predictive Inference for Regression", 2018),),
}


def _enrich_descriptor_metadata(catalog: ComponentCatalog) -> None:
    """Populate family-accurate I/O contracts, references, and honest limitation notes."""
    import dataclasses

    for desc in catalog.list():
        updates: dict[str, Any] = {}
        if not desc.input_contract or not desc.output_contract:
            default_in, default_out = _FAMILY_IO_CONTRACTS.get(
                desc.family, ("Component-specific inputs.", "Component-specific outputs.")
            )
            if not desc.input_contract:
                updates["input_contract"] = default_in
            if not desc.output_contract:
                updates["output_contract"] = default_out
        if not desc.references and desc.id in _KNOWN_REFERENCES:
            updates["references"] = _KNOWN_REFERENCES[desc.id]
        if not desc.known_limitations and not desc.serializable:
            updates["known_limitations"] = (
                "No built-in fitted-state persistence serializer; reconstruct from configuration "
                "or persist learned parameters externally."
            )
        if updates:
            catalog.register(dataclasses.replace(desc, **updates), replace=True)


def _register_activations(catalog: ComponentCatalog) -> None:
    entries = [
        ("relu", "ReLU", "lambdamodels.activations.rectifiers:ReLU", "Rectified Linear Unit.", ()),
        (
            "relu6",
            "ReLU6",
            "lambdamodels.activations.rectifiers:ReLU6",
            "Clamped ReLU in [0, 6].",
            (),
        ),
        (
            "leaky_relu",
            "LeakyReLU",
            "lambdamodels.activations.rectifiers:LeakyReLU",
            "Leaky ReLU with configurable negative slope.",
            ("leakyrelu",),
        ),
        ("prelu", "PReLU", "lambdamodels.activations.rectifiers:PReLU", "Parametric ReLU.", ()),
        ("elu", "ELU", "lambdamodels.activations.rectifiers:ELU", "Exponential Linear Unit.", ()),
        (
            "selu",
            "SELU",
            "lambdamodels.activations.rectifiers:SELU",
            "Scaled Exponential Linear Unit.",
            (),
        ),
        (
            "celu",
            "CELU",
            "lambdamodels.activations.rectifiers:CELU",
            "Continuously Differentiable ELU.",
            (),
        ),
        ("gelu", "GELU", "lambdamodels.activations.smooth:GELU", "Gaussian Error Linear Unit.", ()),
        (
            "silu",
            "SiLU",
            "lambdamodels.activations.smooth:SiLU",
            "Sigmoid Linear Unit (Swish).",
            ("swish",),
        ),
        (
            "mish",
            "Mish",
            "lambdamodels.activations.smooth:Mish",
            "Self-regularized non-monotonic Mish activation.",
            (),
        ),
        (
            "sigmoid",
            "Sigmoid",
            "lambdamodels.activations.smooth:Sigmoid",
            "Logistic sigmoid activation.",
            (),
        ),
        (
            "tanh",
            "Tanh",
            "lambdamodels.activations.smooth:Tanh",
            "Hyperbolic tangent activation.",
            (),
        ),
        (
            "softplus",
            "Softplus",
            "lambdamodels.activations.smooth:Softplus",
            "Smooth approximation of ReLU.",
            (),
        ),
        (
            "softsign",
            "Softsign",
            "lambdamodels.activations.smooth:Softsign",
            "Softsign activation x / (1 + |x|).",
            (),
        ),
        (
            "hardsigmoid",
            "Hardsigmoid",
            "lambdamodels.activations.smooth:Hardsigmoid",
            "Piecewise-linear Hardsigmoid.",
            (),
        ),
        (
            "hardswish",
            "Hardswish",
            "lambdamodels.activations.smooth:Hardswish",
            "Piecewise-linear Hardswish.",
            (),
        ),
        (
            "squareplus",
            "SquarePlus",
            "lambdamodels.activations.smooth:SquarePlus",
            "Algebraic smooth ReLU approximation.",
            ("square_plus",),
        ),
        (
            "identity",
            "Identity",
            "lambdamodels.activations.smooth:Identity",
            "Identity activation.",
            ("none",),
        ),
        (
            "sine",
            "Sine",
            "lambdamodels.activations.periodic:Sine",
            "Periodic sinusoidal activation sin(w0 * x).",
            (),
        ),
        (
            "snake",
            "Snake",
            "lambdamodels.activations.periodic:Snake",
            "Periodic Snake activation x + sin^2(a*x)/a.",
            (),
        ),
        ("glu", "GLU", "lambdamodels.activations.gated:GLU", "Gated Linear Unit.", ()),
        ("reglu", "ReGLU", "lambdamodels.activations.gated:ReGLU", "ReLU-gated Linear Unit.", ()),
        ("geglu", "GEGLU", "lambdamodels.activations.gated:GEGLU", "GELU-gated Linear Unit.", ()),
        (
            "swiglu",
            "SwiGLU",
            "lambdamodels.activations.gated:SwiGLU",
            "SiLU-gated Linear Unit.",
            (),
        ),
        (
            "entmax15",
            "Entmax15",
            "lambdamodels.activations.sparse:Entmax15",
            "Sparse 1.5-entmax probability mapping.",
            (),
        ),
        (
            "entmoid15",
            "Entmoid15",
            "lambdamodels.activations.sparse:Entmoid15",
            "Binary 1.5-entmax (entmoid) mapping.",
            (),
        ),
    ]
    for slug, name, target, desc, aliases in entries:
        catalog.register(
            ComponentDescriptor(
                id=f"activation.{slug}",
                name=name,
                description=desc,
                category="activation",
                family=ModelFamily.ACTIVATION,
                backend=BackendKind.PYTORCH,
                learning_mechanism=LearningMechanism.GRADIENT_BASED
                if slug in {"prelu", "snake"}
                else LearningMechanism.STATELESS,
                target=target,
                optional_dependencies=("torch",),
                capabilities=_NEURAL_OP_CAP,
                aliases=(slug, *aliases),
            )
        )


def _register_normalizations(catalog: ComponentCatalog) -> None:
    entries = [
        (
            "batch_norm",
            "BatchNorm",
            "lambdamodels.normalizations.BatchNorm:BatchNorm",
            "Batch normalization.",
            ("batchnorm",),
        ),
        (
            "layer_norm",
            "LayerNorm",
            "lambdamodels.normalizations.LayerNorm:LayerNorm",
            "Layer normalization.",
            ("layernorm",),
        ),
        (
            "rms_norm",
            "RMSNorm",
            "lambdamodels.normalizations.RMSNorm:RMSNorm",
            "Root Mean Square Layer Normalization.",
            ("rmsnorm",),
        ),
        (
            "group_norm",
            "GroupNorm",
            "lambdamodels.normalizations.GroupNorm:GroupNorm",
            "Group normalization.",
            ("groupnorm",),
        ),
        (
            "instance_norm",
            "InstanceNorm",
            "lambdamodels.normalizations.InstanceNorm:InstanceNorm",
            "Instance normalization.",
            ("instancenorm",),
        ),
        (
            "channel_layer_norm",
            "ChannelLayerNorm",
            "lambdamodels.normalizations.ChannelLayerNorm:ChannelLayerNorm",
            "Channel-first layer normalization.",
            ("channellayernorm",),
        ),
        (
            "l2_norm",
            "L2Norm",
            "lambdamodels.normalizations.L2Norm:L2Norm",
            "L2 unit-norm normalization.",
            ("l2norm",),
        ),
        (
            "scale_norm",
            "ScaleNorm",
            "lambdamodels.normalizations.ScaleNorm:ScaleNorm",
            "Learnable L2 ScaleNorm.",
            ("scalenorm",),
        ),
        (
            "identity",
            "IdentityNorm",
            "lambdamodels.normalizations.IdentityNorm:IdentityNorm",
            "No-op identity normalization.",
            ("identitynorm", "none"),
        ),
    ]
    for slug, name, target, desc, aliases in entries:
        catalog.register(
            ComponentDescriptor(
                id=f"normalization.{slug}",
                name=name,
                description=desc,
                category="normalization",
                family=ModelFamily.NORMALIZATION,
                backend=BackendKind.PYTORCH,
                learning_mechanism=LearningMechanism.STATELESS
                if slug in {"identity", "l2_norm"}
                else LearningMechanism.GRADIENT_BASED,
                target=target,
                optional_dependencies=("torch",),
                capabilities=_NEURAL_OP_CAP,
                aliases=(slug, *aliases),
            )
        )


def _register_pooling(catalog: ComponentCatalog) -> None:
    dense = [
        ("mean", "MeanPooling"),
        ("sum", "SumPooling"),
        ("max", "MaxPooling"),
        ("min", "MinPooling"),
        ("concat_mean_max", "ConcatMeanMaxPooling"),
        ("moment", "MomentPooling"),
        ("statistics", "StatisticsPooling"),
        ("log_sum_exp", "LogSumExpPooling"),
        ("softmax", "SoftmaxPooling"),
        ("gem", "GeneralizedMeanPooling"),
        ("prob_gem", "ProbabilityGeMPooling"),
        ("auto_pool", "AutoPool"),
        ("noisy_or", "NoisyOrPooling"),
        ("top_k", "TopKPooling"),
        ("top_k_mean", "TopKMeanPooling"),
        ("fractional_top_k_mean", "FractionalTopKMeanPooling"),
        ("attention", "AttentionPooling"),
        ("gated_attention", "GatedAttentionPooling"),
        ("multihead_attention", "MultiheadAttentionPooling"),
        ("multihead_gated_attention", "MultiHeadGatedAttentionPooling"),
    ]
    for slug, cls_name in dense:
        catalog.register(
            ComponentDescriptor(
                id=f"pooling.{slug}",
                name=cls_name,
                description=f"Dense masked pooling operator {cls_name}.",
                category="pooling",
                family=ModelFamily.POOLING,
                backend=BackendKind.PYTORCH,
                learning_mechanism=LearningMechanism.GRADIENT_BASED,
                target=f"lambdamodels.pooling.{cls_name}:{cls_name}",
                optional_dependencies=("torch",),
                capabilities=_NEURAL_OP_CAP,
                aliases=(slug,),
            )
        )
    sparse = [
        ("sparse_mean", "SparseMeanPooling"),
        ("sparse_sum", "SparseSumPooling"),
        ("sparse_max", "SparseMaxPooling"),
        ("sparse_attention", "SparseAttentionPooling"),
    ]
    for slug, cls_name in sparse:
        catalog.register(
            ComponentDescriptor(
                id=f"pooling.{slug}",
                name=cls_name,
                description=f"Sparse batch-indexed pooling operator {cls_name}.",
                category="pooling",
                family=ModelFamily.POOLING,
                backend=BackendKind.PYTORCH,
                learning_mechanism=LearningMechanism.GRADIENT_BASED,
                target=f"lambdamodels.pooling.sparse.{cls_name}:{cls_name}",
                optional_dependencies=("torch",),
                capabilities=_NEURAL_OP_CAP,
                aliases=(slug,),
            )
        )


def _register_encodings_and_reg(catalog: ComponentCatalog) -> None:
    encodings = [
        ("sinusoidal", "SinusoidalPositionalEncoding"),
        ("learned_positional", "LearnedPositionalEncoding"),
        ("rotary", "RotaryPositionalEncoding"),
        ("fourier_feature", "FourierFeatureEncoding"),
    ]
    for slug, cls_name in encodings:
        catalog.register(
            ComponentDescriptor(
                id=f"encoding.{slug}",
                name=cls_name,
                description=f"Positional or feature encoding {cls_name}.",
                category="encoding",
                family=ModelFamily.ENCODING,
                backend=BackendKind.PYTORCH,
                learning_mechanism=LearningMechanism.GRADIENT_BASED,
                target=f"lambdamodels.encodings.{cls_name}:{cls_name}",
                optional_dependencies=("torch",),
                capabilities=_NEURAL_OP_CAP,
                aliases=(slug,),
            )
        )
    regs = [
        ("drop_path", "DropPath"),
        ("feature_dropout", "FeatureDropout"),
        ("gaussian_noise", "GaussianNoise"),
    ]
    for slug, cls_name in regs:
        catalog.register(
            ComponentDescriptor(
                id=f"regularization.{slug}",
                name=cls_name,
                description=f"Architectural regularization module {cls_name}.",
                category="regularization",
                family=ModelFamily.REGULARIZATION,
                backend=BackendKind.PYTORCH,
                learning_mechanism=LearningMechanism.STATELESS,
                target=f"lambdamodels.regularization.{cls_name}:{cls_name}",
                optional_dependencies=("torch",),
                capabilities=_NEURAL_OP_CAP,
                aliases=(slug,),
            )
        )


def _register_distances_kernels_similarities(catalog: ComponentCatalog) -> None:
    dists = [
        ("euclidean", "EuclideanDistance"),
        ("squared_euclidean", "SquaredEuclideanDistance"),
        ("manhattan", "ManhattanDistance"),
        ("minkowski", "MinkowskiDistance"),
        ("chebyshev", "ChebyshevDistance"),
        ("cosine", "CosineDistance"),
        ("angular", "AngularDistance"),
        ("mahalanobis", "MahalanobisDistance"),
    ]
    for slug, cls_name in dists:
        catalog.register(
            ComponentDescriptor(
                id=f"distance.{slug}",
                name=cls_name,
                description=f"Differentiable PyTorch vector distance {cls_name}.",
                category="distance",
                family=ModelFamily.DISTANCE,
                backend=BackendKind.PYTORCH,
                learning_mechanism=LearningMechanism.STATELESS,
                target=f"lambdamodels.distances.{cls_name}:{cls_name}",
                optional_dependencies=("torch",),
                capabilities=_NEURAL_OP_CAP,
                aliases=(slug,),
            )
        )
    kernels = [
        ("rbf", "RBFKernel"),
        ("laplacian", "LaplacianKernel"),
        ("polynomial", "PolynomialKernel"),
    ]
    for slug, cls_name in kernels:
        catalog.register(
            ComponentDescriptor(
                id=f"kernel.{slug}",
                name=cls_name,
                description=f"Differentiable PyTorch kernel {cls_name}.",
                category="kernel",
                family=ModelFamily.KERNEL,
                backend=BackendKind.PYTORCH,
                learning_mechanism=LearningMechanism.STATELESS,
                target=f"lambdamodels.kernels.{cls_name}:{cls_name}",
                optional_dependencies=("torch",),
                capabilities=_NEURAL_OP_CAP,
                aliases=(slug,),
            )
        )
    sims = [
        ("cosine", "CosineSimilarity"),
        ("dot_product", "DotProductSimilarity"),
        ("bilinear", "BilinearSimilarity"),
    ]
    for slug, cls_name in sims:
        catalog.register(
            ComponentDescriptor(
                id=f"similarity.{slug}",
                name=cls_name,
                description=f"Differentiable PyTorch similarity {cls_name}.",
                category="similarity",
                family=ModelFamily.SIMILARITY,
                backend=BackendKind.PYTORCH,
                learning_mechanism=LearningMechanism.GRADIENT_BASED
                if slug == "bilinear"
                else LearningMechanism.STATELESS,
                target=f"lambdamodels.similarities.{cls_name}:{cls_name}",
                optional_dependencies=("torch",),
                capabilities=_NEURAL_OP_CAP,
                aliases=(slug,),
            )
        )


def _register_neural_models(catalog: ComponentCatalog) -> None:
    catalog.register(
        ComponentDescriptor(
            id="neural.mlp",
            name="MLP",
            description="Configurable Multi-Layer Perceptron with per-layer activation, normalization, dropout, and residual connections.",
            category="model",
            family=ModelFamily.DENSE,
            backend=BackendKind.PYTORCH,
            learning_mechanism=LearningMechanism.GRADIENT_BASED,
            target="lambdamodels.models.dense.MLP:MLP",
            optional_dependencies=("torch",),
            capabilities=_NEURAL_CAP,
            aliases=("mlp",),
            config_class="lambdamodels.config.schema:MLPConfig",
            input_contract="Tensor of shape (*, in_features)",
            output_contract="Tensor of shape (*, out_features)",
        )
    )
    neural_specs: list[tuple[str, str, ModelFamily, str, str, tuple[str, ...]]] = [
        # Tabular
        (
            "neural.residual_mlp",
            "ResidualMLP",
            ModelFamily.TABULAR,
            "lambdamodels.models.tabular.ResidualMLP:ResidualMLP",
            "Residual dense MLP for tabular data.",
            ("residualmlp",),
        ),
        (
            "neural.autoint",
            "AutoInt",
            ModelFamily.TABULAR,
            "lambdamodels.models.tabular.AutoInt:AutoInt",
            "Automatic Feature Interaction learning via self-attention.",
            ("autoint",),
        ),
        (
            "neural.deepfm",
            "DeepFM",
            ModelFamily.TABULAR,
            "lambdamodels.models.tabular.DeepFM:DeepFM",
            "Factorization-Machine based neural network.",
            ("deepfm",),
        ),
        (
            "neural.ft_transformer",
            "FTTransformer",
            ModelFamily.TABULAR,
            "lambdamodels.models.tabular.FTTransformer:FTTransformer",
            "Feature Tokenizer + Transformer for tabular data.",
            ("fttransformer",),
        ),
        (
            "neural.saint",
            "SAINT",
            ModelFamily.TABULAR,
            "lambdamodels.models.tabular.SAINT:SAINT",
            "Self-Attention and Intersample Attention Transformer.",
            ("saint",),
        ),
        (
            "neural.tabnet",
            "TabNet",
            ModelFamily.TABULAR,
            "lambdamodels.models.tabular.TabNet:TabNet",
            "Attentive interpretable tabular learning architecture.",
            ("tabnet",),
        ),
        # Graph
        (
            "neural.gcn",
            "GCN",
            ModelFamily.GRAPH,
            "lambdamodels.models.graph.GCN:GCN",
            "Graph Convolutional Network.",
            ("gcn",),
        ),
        (
            "neural.gat",
            "GAT",
            ModelFamily.GRAPH,
            "lambdamodels.models.graph.GAT:GAT",
            "Graph Attention Network.",
            ("gat",),
        ),
        (
            "neural.gatv2",
            "GATv2",
            ModelFamily.GRAPH,
            "lambdamodels.models.graph.attention.GATv2:GATv2",
            "Dynamic Graph Attention Network v2.",
            ("gatv2",),
        ),
        (
            "neural.gin",
            "GIN",
            ModelFamily.GRAPH,
            "lambdamodels.models.graph.GIN:GIN",
            "Graph Isomorphism Network.",
            ("gin",),
        ),
        (
            "neural.gine",
            "GINE",
            ModelFamily.GRAPH,
            "lambdamodels.models.graph.message_passing.GINE:GINE",
            "Edge-conditioned Graph Isomorphism Network.",
            ("gine",),
        ),
        (
            "neural.graphsage",
            "GraphSAGE",
            ModelFamily.GRAPH,
            "lambdamodels.models.graph.GraphSAGE:GraphSAGE",
            "Inductive GraphSAGE network.",
            ("graphsage",),
        ),
        (
            "neural.nnconv",
            "NNConv",
            ModelFamily.GRAPH,
            "lambdamodels.models.graph.message_passing.NNConv:NNConv",
            "Edge-network conditioned message passing.",
            ("nnconv",),
        ),
        (
            "neural.pna",
            "PNA",
            ModelFamily.GRAPH,
            "lambdamodels.models.graph.message_passing.PNA:PNA",
            "Principal Neighbourhood Aggregation network.",
            ("pna",),
        ),
        (
            "neural.relational_gcn",
            "RelationalGCN",
            ModelFamily.GRAPH,
            "lambdamodels.models.graph.message_passing.RelationalGCN:RelationalGCN",
            "Relational Graph Convolutional Network.",
            ("rgcn", "relationalgcn"),
        ),
        (
            "neural.graph_transformer",
            "GraphTransformer",
            ModelFamily.GRAPH,
            "lambdamodels.models.graph.attention.GraphTransformer:GraphTransformer",
            "Graph Transformer with optional edge bias.",
            ("graphtransformer",),
        ),
        (
            "neural.structural_graph_transformer",
            "StructuralGraphTransformer",
            ModelFamily.GRAPH,
            "lambdamodels.models.graph.attention.StructuralGraphTransformer:StructuralGraphTransformer",
            "Graph Transformer with structural positional encodings.",
            ("structuralgraphtransformer",),
        ),
        # Equivariant & Geometric
        (
            "neural.egnn",
            "EGNN",
            ModelFamily.EQUIVARIANT,
            "lambdamodels.models.equivariant.EGNN:EGNN",
            "E(n)-Equivariant Graph Neural Network.",
            ("egnn",),
        ),
        (
            "neural.gvpgnn",
            "GVPGNN",
            ModelFamily.EQUIVARIANT,
            "lambdamodels.models.equivariant.GVPGNN:GVPGNN",
            "Geometric Vector Perceptron GNN.",
            ("gvpgnn",),
        ),
        (
            "neural.painn",
            "PaiNN",
            ModelFamily.EQUIVARIANT,
            "lambdamodels.models.equivariant.PaiNN:PaiNN",
            "Polarizable Atom Interaction Neural Network.",
            ("painn",),
        ),
        (
            "neural.tensor_field_network",
            "TensorFieldNetwork",
            ModelFamily.EQUIVARIANT,
            "lambdamodels.models.equivariant.TensorFieldNetwork:TensorFieldNetwork",
            "SE(3)-equivariant Tensor Field Network.",
            ("tfn", "tensorfieldnetwork"),
        ),
        (
            "neural.schnet",
            "SchNet",
            ModelFamily.EQUIVARIANT,
            "lambdamodels.models.equivariant.geometric.SchNet:SchNet",
            "Continuous-filter convolutional geometric network.",
            ("schnet",),
        ),
        (
            "neural.dimenet",
            "DimeNet",
            ModelFamily.EQUIVARIANT,
            "lambdamodels.models.equivariant.geometric.DimeNet:DimeNet",
            "Directional Message Passing Neural Network.",
            ("dimenet",),
        ),
        # Vision
        (
            "neural.cnn2d",
            "CNN2D",
            ModelFamily.VISION,
            "lambdamodels.models.vision.CNN2D:CNN2D",
            "2D Convolutional Neural Network.",
            ("cnn2d",),
        ),
        (
            "neural.resnet2d",
            "ResNet2D",
            ModelFamily.VISION,
            "lambdamodels.models.vision.ResNet2D:ResNet2D",
            "2D Residual Network.",
            ("resnet2d",),
        ),
        (
            "neural.unet2d",
            "UNet2D",
            ModelFamily.VISION,
            "lambdamodels.models.vision.UNet2D:UNet2D",
            "2D U-Net encoder-decoder with skip connections.",
            ("unet2d",),
        ),
        (
            "neural.convnext2d",
            "ConvNeXt2D",
            ModelFamily.VISION,
            "lambdamodels.models.vision.ConvNeXt2D:ConvNeXt2D",
            "2D ConvNeXt architecture.",
            ("convnext2d",),
        ),
        (
            "neural.mobilenetv2",
            "MobileNetV2",
            ModelFamily.VISION,
            "lambdamodels.models.vision.MobileNetV2:MobileNetV2",
            "MobileNetV2 with inverted residual blocks.",
            ("mobilenetv2",),
        ),
        (
            "neural.vit2d",
            "VisionTransformer2D",
            ModelFamily.VISION,
            "lambdamodels.models.vision.VisionTransformer2D:VisionTransformer2D",
            "2D Vision Transformer.",
            ("visiontransformer2d", "vit"),
        ),
        (
            "neural.fpn2d",
            "FeaturePyramidNetwork2D",
            ModelFamily.VISION,
            "lambdamodels.models.vision.FeaturePyramidNetwork2D:FeaturePyramidNetwork2D",
            "2D Feature Pyramid Network.",
            ("featurepyramidnetwork2d", "fpn"),
        ),
        # Sequence
        (
            "neural.rnn",
            "RNNModel",
            ModelFamily.SEQUENCE,
            "lambdamodels.models.sequence.RNNModel:RNNModel",
            "Elman Recurrent Neural Network.",
            ("rnn",),
        ),
        (
            "neural.gru",
            "GRUModel",
            ModelFamily.SEQUENCE,
            "lambdamodels.models.sequence.GRUModel:GRUModel",
            "Gated Recurrent Unit network.",
            ("gru",),
        ),
        (
            "neural.lstm",
            "LSTMModel",
            ModelFamily.SEQUENCE,
            "lambdamodels.models.sequence.LSTMModel:LSTMModel",
            "Long Short-Term Memory network.",
            ("lstm",),
        ),
        (
            "neural.tcn",
            "TemporalConvNet",
            ModelFamily.SEQUENCE,
            "lambdamodels.models.sequence.TemporalConvNet:TemporalConvNet",
            "Dilated Causal Temporal Convolutional Network.",
            ("tcn", "temporalconvnet"),
        ),
        (
            "neural.conformer",
            "ConformerModel",
            ModelFamily.SEQUENCE,
            "lambdamodels.models.sequence.ConformerModel:ConformerModel",
            "Convolution-augmented Transformer.",
            ("conformer",),
        ),
        (
            "neural.transformer_encoder",
            "TransformerEncoderModel",
            ModelFamily.SEQUENCE,
            "lambdamodels.models.sequence.TransformerEncoderModel:TransformerEncoderModel",
            "Transformer encoder for sequences.",
            ("transformerencoder",),
        ),
        (
            "neural.transformer_decoder",
            "TransformerDecoderModel",
            ModelFamily.SEQUENCE,
            "lambdamodels.models.sequence.TransformerDecoderModel:TransformerDecoderModel",
            "Causal Transformer decoder.",
            ("transformerdecoder",),
        ),
        (
            "neural.transformer_seq2seq",
            "TransformerSeq2Seq",
            ModelFamily.SEQUENCE,
            "lambdamodels.models.sequence.TransformerSeq2Seq:TransformerSeq2Seq",
            "Encoder-decoder sequence-to-sequence Transformer.",
            ("transformerseq2seq",),
        ),
        (
            "neural.state_space_adapter",
            "StateSpaceAdapter",
            ModelFamily.SEQUENCE,
            "lambdamodels.models.sequence.StateSpaceAdapter:StateSpaceAdapter",
            "Structured state-space sequence adapter.",
            ("ssm", "statespaceadapter"),
        ),
        # Sets
        (
            "neural.deepsets",
            "DeepSets",
            ModelFamily.SETS,
            "lambdamodels.models.sets.DeepSets:DeepSets",
            "Permutation-invariant/equivariant DeepSets.",
            ("deepsets",),
        ),
        (
            "neural.set_transformer",
            "SetTransformer",
            ModelFamily.SETS,
            "lambdamodels.models.sets.SetTransformer:SetTransformer",
            "Attention-based Set Transformer.",
            ("settransformer",),
        ),
        # Differentiable Trees
        (
            "neural.grande",
            "GRANDE",
            ModelFamily.DIFFERENTIABLE_TREES,
            "lambdamodels.models.trees.GRANDE:GRANDE",
            "Gradient-based Decision Tree Ensemble.",
            ("grande",),
        ),
        (
            "neural.gradtree",
            "GradTree",
            ModelFamily.DIFFERENTIABLE_TREES,
            "lambdamodels.models.trees.GradTree:GradTree",
            "Differentiable Gradient-based Decision Tree.",
            ("gradtree",),
        ),
        (
            "neural.node",
            "NODE",
            ModelFamily.DIFFERENTIABLE_TREES,
            "lambdamodels.models.trees.NODE:NODE",
            "Neural Oblivious Decision Ensembles.",
            ("node",),
        ),
        (
            "neural.oblivious_decision_tree",
            "ObliviousDecisionTree",
            ModelFamily.DIFFERENTIABLE_TREES,
            "lambdamodels.models.trees.ObliviousDecisionTree:ObliviousDecisionTree",
            "Differentiable Oblivious Decision Tree.",
            ("odt", "obliviousdecisiontree"),
        ),
        # Composition & Generative
        (
            "neural.autoencoder",
            "AutoEncoder",
            ModelFamily.COMPOSITION,
            "lambdamodels.models.composition.AutoEncoder:AutoEncoder",
            "Composable encoder-decoder AutoEncoder.",
            ("autoencoder",),
        ),
        (
            "neural.vae",
            "VariationalAutoEncoder",
            ModelFamily.GENERATIVE,
            "lambdamodels.models.composition.VariationalAutoEncoder:VariationalAutoEncoder",
            "Variational AutoEncoder.",
            ("vae",),
        ),
        (
            "neural.ensemble",
            "EnsembleModel",
            ModelFamily.COMPOSITION,
            "lambdamodels.models.composition.EnsembleModel:EnsembleModel",
            "Composable neural ensemble.",
            ("ensemble",),
        ),
        (
            "neural.moe",
            "MixtureOfExperts",
            ModelFamily.COMPOSITION,
            "lambdamodels.models.composition.MixtureOfExperts:MixtureOfExperts",
            "Gated Mixture of Experts.",
            ("moe", "mixtureofexperts"),
        ),
        (
            "neural.multitask",
            "MultiTaskModel",
            ModelFamily.COMPOSITION,
            "lambdamodels.models.composition.MultiTaskModel:MultiTaskModel",
            "Shared-backbone multi-task model.",
            ("multitask",),
        ),
        (
            "neural.siamese",
            "SiameseModel",
            ModelFamily.COMPOSITION,
            "lambdamodels.models.composition.SiameseModel:SiameseModel",
            "Siamese twin-encoder model.",
            ("siamese",),
        ),
        (
            "neural.gaussian_diffusion",
            "GaussianDiffusion",
            ModelFamily.GENERATIVE,
            "lambdamodels.models.generative.GaussianDiffusion:GaussianDiffusion",
            "Denoising Diffusion Probabilistic Model.",
            ("diffusion", "gaussiandiffusion"),
        ),
        (
            "neural.vq_vae",
            "VectorQuantizedAutoEncoder",
            ModelFamily.GENERATIVE,
            "lambdamodels.models.generative.VectorQuantizedAutoEncoder:VectorQuantizedAutoEncoder",
            "Vector-Quantized Variational AutoEncoder.",
            ("vqvae",),
        ),
        # Scientific
        (
            "neural.siren",
            "SIREN",
            ModelFamily.SCIENTIFIC,
            "lambdamodels.models.scientific.SIREN:SIREN",
            "Sinusoidal Representation Network.",
            ("siren",),
        ),
        (
            "neural.deeponet",
            "DeepONet",
            ModelFamily.SCIENTIFIC,
            "lambdamodels.models.scientific.DeepONet:DeepONet",
            "Deep Operator Network.",
            ("deeponet",),
        ),
        (
            "neural.fno1d",
            "FourierNeuralOperator1D",
            ModelFamily.SCIENTIFIC,
            "lambdamodels.models.scientific.FourierNeuralOperator1D:FourierNeuralOperator1D",
            "1D Fourier Neural Operator.",
            ("fno1d",),
        ),
        (
            "neural.neural_ode",
            "NeuralODE",
            ModelFamily.SCIENTIFIC,
            "lambdamodels.models.scientific.NeuralODE:NeuralODE",
            "Continuous-depth Neural Ordinary Differential Equation.",
            ("neuralode",),
        ),
        (
            "neural.neural_cde",
            "NeuralCDE",
            ModelFamily.SCIENTIFIC,
            "lambdamodels.models.scientific.NeuralCDE:NeuralCDE",
            "Neural Controlled Differential Equation.",
            ("neuralcde",),
        ),
    ]
    component_fields_map: dict[str, tuple[str, ...]] = {
        "neural.autoencoder": ("encoder", "decoder", "latent_transform", "output_transform"),
        "neural.vae": (
            "encoder",
            "decoder",
            "mean_head",
            "log_variance_head",
            "latent_transform",
            "output_transform",
        ),
        "neural.ensemble": ("models",),
        "neural.moe": ("experts", "gate"),
        "neural.multitask": ("backbone", "heads"),
        "neural.siamese": ("encoder", "comparator", "head"),
        "neural.vq_vae": ("encoder", "decoder"),
        "neural.gaussian_diffusion": ("denoiser", "schedule"),
        "neural.fpn2d": ("backbone",),
        "neural.state_space_adapter": ("module",),
        "neural.deeponet": ("branch", "trunk"),
        "neural.neural_ode": ("dynamics",),
        "neural.neural_cde": ("vector_field", "initial_encoder", "output"),
    }
    status_overrides: dict[str, tuple[str, str]] = {
        "neural.grande": (
            "partial_core",
            "Implements the differentiable neural tree ensemble core; external boosting/training loop belongs in LambdaTrain.",
        ),
        "neural.state_space_adapter": (
            "adapter",
            "Adapter wrapping a caller-supplied state-space sequence module.",
        ),
    }
    for cid, name, family, target, desc, aliases in neural_specs:
        impl_status, limitations = status_overrides.get(cid, ("full", ""))
        catalog.register(
            ComponentDescriptor(
                id=cid,
                name=name,
                description=desc,
                category="model",
                family=family,
                backend=BackendKind.PYTORCH,
                learning_mechanism=LearningMechanism.GRADIENT_BASED,
                target=target,
                optional_dependencies=("torch",),
                capabilities=_NEURAL_CAP,
                aliases=aliases,
                component_fields=component_fields_map.get(cid, ()),
                implementation_status=impl_status,
                known_limitations=limitations,
            )
        )

    for slug, cls_name, desc in (
        ("classification", "ClassificationHead", "Classification logit head."),
        ("regression", "RegressionHead", "Continuous regression head."),
        ("reconstruction", "ReconstructionHead", "Reconstruction head for pretraining/decoders."),
        ("projection", "ProjectionHead", "Projection head with optional L2 normalization."),
    ):
        catalog.register(
            ComponentDescriptor(
                id=f"head.{slug}",
                name=cls_name,
                description=desc,
                category="head",
                family=ModelFamily.HEAD,
                backend=BackendKind.PYTORCH,
                learning_mechanism=LearningMechanism.GRADIENT_BASED,
                target=f"lambdamodels.models.heads:{cls_name}",
                optional_dependencies=("torch",),
                capabilities=_NEURAL_CAP,
                aliases=(slug, cls_name.lower()),
            )
        )
    catalog.register(
        ComponentDescriptor(
            id="neural.encoder_head",
            name="EncoderHeadModel",
            description="Composable encoder-head architecture for pretraining and transfer learning.",
            category="model",
            family=ModelFamily.COMPOSITION,
            backend=BackendKind.PYTORCH,
            learning_mechanism=LearningMechanism.GRADIENT_BASED,
            target="lambdamodels.models.heads:EncoderHeadModel",
            optional_dependencies=("torch",),
            capabilities=_NEURAL_CAP,
            aliases=("encoder_head",),
            component_fields=("encoder", "head"),
        )
    )
    catalog.register(
        ComponentDescriptor(
            id="neural.structured_model",
            name="StructuredModel",
            description="Composable encoder with named structured representation routing to multiple heads.",
            category="model",
            family=ModelFamily.COMPOSITION,
            backend=BackendKind.PYTORCH,
            learning_mechanism=LearningMechanism.GRADIENT_BASED,
            target="lambdamodels.models.heads:StructuredModel",
            optional_dependencies=("torch",),
            capabilities=_NEURAL_CAP,
            aliases=("structured_model", "routed_model"),
            component_fields=("encoder", "heads"),
        )
    )


def _register_classical_models(catalog: ComponentCatalog) -> None:
    sklearn_models = [
        (
            "linear_regression",
            "LinearRegression",
            False,
            "Ordinary least squares linear regression.",
        ),
        ("ridge_regressor", "RidgeRegressor", False, "L2-regularized linear regression (Ridge)."),
        ("lasso_regressor", "LassoRegressor", False, "L1-regularized linear regression (Lasso)."),
        (
            "logistic_regression",
            "LogisticRegression",
            True,
            "Regularized logistic regression classifier.",
        ),
        (
            "decision_tree_classifier",
            "DecisionTreeClassifier",
            True,
            "CART decision tree classifier.",
        ),
        (
            "decision_tree_regressor",
            "DecisionTreeRegressor",
            False,
            "CART decision tree regressor.",
        ),
        ("random_forest_classifier", "RandomForestClassifier", True, "Random forest classifier."),
        ("random_forest_regressor", "RandomForestRegressor", False, "Random forest regressor."),
        (
            "extra_trees_classifier",
            "ExtraTreesClassifier",
            True,
            "Extremely randomized trees classifier.",
        ),
        (
            "extra_trees_regressor",
            "ExtraTreesRegressor",
            False,
            "Extremely randomized trees regressor.",
        ),
        (
            "gradient_boosting_classifier",
            "GradientBoostingClassifier",
            True,
            "Gradient boosted trees classifier.",
        ),
        (
            "gradient_boosting_regressor",
            "GradientBoostingRegressor",
            False,
            "Gradient boosted trees regressor.",
        ),
        ("svc", "SVC", True, "Support Vector Classification."),
        ("svr", "SVR", False, "Support Vector Regression."),
    ]
    for slug, name, is_clf, desc in sklearn_models:
        catalog.register(
            ComponentDescriptor(
                id=f"classical.{slug}",
                name=name,
                description=desc,
                category="model",
                family=ModelFamily.CLASSICAL,
                backend=BackendKind.SCIKIT_LEARN,
                learning_mechanism=LearningMechanism.SELF_FITTING,
                target=f"lambdamodels.models.classical.sklearn_estimators:build_{slug}",
                optional_dependencies=("scikit-learn",),
                capabilities=_CLASSICAL_CLF_CAP if is_clf else _CLASSICAL_REG_CAP,
                aliases=(slug,),
                implementation_status="adapter",
            )
        )
    boosting = [
        ("xgboost_classifier", "XGBoostClassifier", BackendKind.XGBOOST, True, "xgboost"),
        ("xgboost_regressor", "XGBoostRegressor", BackendKind.XGBOOST, False, "xgboost"),
        ("lightgbm_classifier", "LightGBMClassifier", BackendKind.LIGHTGBM, True, "lightgbm"),
        ("lightgbm_regressor", "LightGBMRegressor", BackendKind.LIGHTGBM, False, "lightgbm"),
        ("catboost_classifier", "CatBoostClassifier", BackendKind.CATBOOST, True, "catboost"),
        ("catboost_regressor", "CatBoostRegressor", BackendKind.CATBOOST, False, "catboost"),
    ]
    for slug, name, backend, is_clf, pkg in boosting:
        catalog.register(
            ComponentDescriptor(
                id=f"classical.{slug}",
                name=name,
                description=f"Optional {backend.value} gradient boosting adapter.",
                category="model",
                family=ModelFamily.CLASSICAL,
                backend=backend,
                learning_mechanism=LearningMechanism.SELF_FITTING,
                target=f"lambdamodels.models.classical.boosting:build_{slug}",
                optional_dependencies=(pkg,),
                capabilities=_CLASSICAL_CLF_CAP if is_clf else _CLASSICAL_REG_CAP,
                aliases=(slug,),
                implementation_status="adapter",
            )
        )


def _register_clustering(catalog: ComponentCatalog) -> None:
    specs = [
        ("kmeans", "KMeans", True, False, "Lloyd/Elkan K-Means clustering."),
        ("minibatch_kmeans", "MiniBatchKMeans", True, False, "Mini-Batch K-Means clustering."),
        ("agglomerative", "Agglomerative", False, True, "Hierarchical agglomerative clustering."),
        ("dbscan", "DBSCAN", False, True, "Density-based spatial clustering (DBSCAN)."),
        ("hdbscan", "HDBSCAN", False, True, "Hierarchical density-based clustering (HDBSCAN)."),
        (
            "kmedoids",
            "KMedoids",
            False,
            True,
            "PAM K-Medoids clustering for vector or precomputed dissimilarities.",
        ),
    ]
    for slug, cls_name, oos, precomp, desc in specs:
        catalog.register(
            ComponentDescriptor(
                id=f"clustering.{slug}",
                name=cls_name,
                description=desc,
                category="clustering",
                family=ModelFamily.CLUSTERING,
                backend=BackendKind.SCIKIT_LEARN,
                learning_mechanism=LearningMechanism.UNSUPERVISED_FITTING,
                target=f"lambdamodels.clustering.algorithms.{cls_name}:{cls_name}",
                optional_dependencies=("scikit-learn",),
                capabilities=CapabilityProfile(
                    supports_cluster=True,
                    supports_out_of_sample_predict=oos,
                    supports_precomputed_distance=precomp,
                    stateful=True,
                ),
                aliases=(slug,),
                serializable=False,
            )
        )


def _register_optimal_transport(catalog: ComponentCatalog) -> None:
    catalog.register(
        ComponentDescriptor(
            id="ot.fgw",
            name="FusedGromovWassersteinDistance",
            description="Fused Gromov-Wasserstein structured dissimilarity operator.",
            category="optimal_transport",
            family=ModelFamily.OPTIMAL_TRANSPORT,
            backend=BackendKind.POT,
            learning_mechanism=LearningMechanism.STATELESS,
            target="lambdamodels.optimal_transport.FusedGromovWassersteinDistance:FusedGromovWassersteinDistance",
            optional_dependencies=("POT", "scipy"),
            capabilities=CapabilityProfile(),
            aliases=("fgw", "fused_gromov_wasserstein"),
            serializable=False,
            references=(
                ScientificReference(
                    "Vayer et al., Fused Gromov-Wasserstein Distance for Structured Objects", 2020
                ),
            ),
        )
    )
    catalog.register(
        ComponentDescriptor(
            id="ot.fgw_barycenter",
            name="FGWBarycenter",
            description="Fused Gromov-Wasserstein Fréchet barycenter solver.",
            category="optimal_transport",
            family=ModelFamily.OPTIMAL_TRANSPORT,
            backend=BackendKind.POT,
            learning_mechanism=LearningMechanism.STATELESS,
            target="lambdamodels.optimal_transport.FGWBarycenter:FGWBarycenter",
            optional_dependencies=("POT", "scipy"),
            capabilities=CapabilityProfile(),
            aliases=("fgw_barycenter",),
            serializable=False,
        )
    )


def _register_preprocessing(catalog: ComponentCatalog) -> None:
    items = [
        (
            "categorical_encoder",
            "CategoricalFeatureEncoder",
            "lambdamodels.preprocessing.categorical:CategoricalFeatureEncoder",
            BackendKind.NUMPY,
            (),
        ),
        (
            "train_standardizer",
            "TrainStandardizer",
            "lambdamodels.preprocessing.scalers:TrainStandardizer",
            BackendKind.NUMPY,
            (),
        ),
        (
            "standard_scaler",
            "StandardScaler",
            "lambdamodels.preprocessing.scalers:StandardScaler",
            BackendKind.SCIKIT_LEARN,
            ("scikit-learn",),
        ),
        (
            "minmax_scaler",
            "MinMaxScaler",
            "lambdamodels.preprocessing.scalers:MinMaxScaler",
            BackendKind.SCIKIT_LEARN,
            ("scikit-learn",),
        ),
        (
            "robust_scaler",
            "RobustScaler",
            "lambdamodels.preprocessing.scalers:RobustScaler",
            BackendKind.SCIKIT_LEARN,
            ("scikit-learn",),
        ),
        (
            "simple_imputer",
            "SimpleImputer",
            "lambdamodels.preprocessing.imputers:SimpleImputer",
            BackendKind.SCIKIT_LEARN,
            ("scikit-learn",),
        ),
        (
            "knn_imputer",
            "KNNImputer",
            "lambdamodels.preprocessing.imputers:KNNImputer",
            BackendKind.SCIKIT_LEARN,
            ("scikit-learn",),
        ),
        (
            "iterative_imputer",
            "IterativeImputer",
            "lambdamodels.preprocessing.imputers:IterativeImputer",
            BackendKind.SCIKIT_LEARN,
            ("scikit-learn",),
        ),
        (
            "ordinal_encoder",
            "OrdinalEncoder",
            "lambdamodels.preprocessing.encoders:OrdinalEncoder",
            BackendKind.SCIKIT_LEARN,
            ("scikit-learn",),
        ),
        (
            "one_hot_encoder",
            "OneHotEncoder",
            "lambdamodels.preprocessing.encoders:OneHotEncoder",
            BackendKind.SCIKIT_LEARN,
            ("scikit-learn",),
        ),
        (
            "log1p",
            "Log1pTransformer",
            "lambdamodels.preprocessing.transforms:Log1pTransformer",
            BackendKind.NUMPY,
            (),
        ),
        (
            "power_transformer",
            "PowerTransformer",
            "lambdamodels.preprocessing.transforms:PowerTransformer",
            BackendKind.SCIKIT_LEARN,
            ("scikit-learn",),
        ),
        (
            "quantile_transformer",
            "QuantileTransformer",
            "lambdamodels.preprocessing.transforms:QuantileTransformer",
            BackendKind.SCIKIT_LEARN,
            ("scikit-learn",),
        ),
        (
            "pca",
            "PCATransformer",
            "lambdamodels.preprocessing.reduction:PCATransformer",
            BackendKind.SCIKIT_LEARN,
            ("scikit-learn",),
        ),
        (
            "variance_threshold",
            "VarianceThresholdSelector",
            "lambdamodels.preprocessing.selection:VarianceThresholdSelector",
            BackendKind.SCIKIT_LEARN,
            ("scikit-learn",),
        ),
        (
            "select_k_best",
            "SelectKBestSelector",
            "lambdamodels.preprocessing.selection:SelectKBestSelector",
            BackendKind.SCIKIT_LEARN,
            ("scikit-learn",),
        ),
    ]
    for slug, name, target, backend, deps in items:
        catalog.register(
            ComponentDescriptor(
                id=f"preprocessing.{slug}",
                name=name,
                description=f"Preprocessing component {name}.",
                category="preprocessing",
                family=ModelFamily.PREPROCESSING,
                backend=backend,
                learning_mechanism=LearningMechanism.UNSUPERVISED_FITTING,
                target=target,
                optional_dependencies=deps,
                capabilities=_PREPROC_CAP,
                aliases=(slug,),
                serializable=slug in {"categorical_encoder", "train_standardizer"},
            )
        )


def _register_topology_and_uncertainty(catalog: ComponentCatalog) -> None:
    catalog.register(
        ComponentDescriptor(
            id="topology.superlevel_merge_tree",
            name="SuperlevelMergeTree",
            description="Superlevel-set merge tree filtration on weighted vertex graphs.",
            category="topology",
            family=ModelFamily.TOPOLOGY,
            backend=BackendKind.NUMPY,
            learning_mechanism=LearningMechanism.STATELESS,
            target="lambdamodels.topology.SuperlevelMergeTree:SuperlevelMergeTree",
            aliases=("superlevel_merge_tree", "merge_tree"),
            serializable=False,
        )
    )
    catalog.register(
        ComponentDescriptor(
            id="topology.stable_region_selector",
            name="StableRegionSelector",
            description="Persistence-based stable topological region selector.",
            category="topology",
            family=ModelFamily.TOPOLOGY,
            backend=BackendKind.NUMPY,
            learning_mechanism=LearningMechanism.STATELESS,
            target="lambdamodels.topology.StableRegionSelector:StableRegionSelector",
            aliases=("stable_region_selector",),
            serializable=False,
        )
    )
    catalog.register(
        ComponentDescriptor(
            id="uncertainty.temperature_scaler",
            name="TemperatureScaler",
            description="Post-hoc positive scalar temperature calibration for logits.",
            category="uncertainty",
            family=ModelFamily.UNCERTAINTY,
            backend=BackendKind.PYTORCH,
            learning_mechanism=LearningMechanism.CALIBRATION,
            target="lambdamodels.uncertainty.TemperatureScaler:TemperatureScaler",
            optional_dependencies=("torch",),
            capabilities=CapabilityProfile(
                differentiable=True, supports_fit=True, supports_forward=True, stateful=True
            ),
            aliases=("temperature_scaler",),
        )
    )
    catalog.register(
        ComponentDescriptor(
            id="uncertainty.conformal_interval",
            name="ConformalPredictionInterval",
            description="Split-conformal distribution-free regression prediction intervals.",
            category="uncertainty",
            family=ModelFamily.UNCERTAINTY,
            backend=BackendKind.PYTORCH,
            learning_mechanism=LearningMechanism.CALIBRATION,
            target="lambdamodels.uncertainty.ConformalPredictionInterval:ConformalPredictionInterval",
            optional_dependencies=("torch",),
            capabilities=CapabilityProfile(supports_fit=True, supports_forward=True, stateful=True),
            aliases=("conformal_interval", "conformal_prediction_interval"),
        )
    )
    catalog.register(
        ComponentDescriptor(
            id="uncertainty.empirical_null_calibrator",
            name="EmpiricalNullCalibrator",
            description="Inclusive-tail add-one rank calibration under exchangeable controls.",
            category="uncertainty",
            family=ModelFamily.UNCERTAINTY,
            backend=BackendKind.NUMPY,
            learning_mechanism=LearningMechanism.CALIBRATION,
            target="lambdamodels.uncertainty.EmpiricalNullCalibrator:EmpiricalNullCalibrator",
            capabilities=CapabilityProfile(supports_fit=True, stateful=True),
            aliases=("empirical_null_calibrator",),
            serializable=False,
        )
    )
