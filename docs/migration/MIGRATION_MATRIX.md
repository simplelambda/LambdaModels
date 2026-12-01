# LambdaModels Migration Matrix

## Source Audit Metadata

- **Source repository**: `SimpleLambda/LambdaForge`
- **Source git revision**: `4b749b24c750b5a99bca0695141ef93a0749817d`
- **Source working tree state**: Clean (`git status --short` empty at audit start)
- **Destination repository**: `SimpleLambda/LambdaModels`
- **Migration policy**: LambdaForge remains completely unchanged. All migrated components are reviewed, decoupled from LambdaForge infrastructure (`Work`, `PluginRegistry`, `ImmutableJson`, `catalog`), given unified configuration and registry metadata, and verified with native and parity tests.

## Status Legend

- `PENDING`: Inventoried, not yet migrated.
- `IN_PROGRESS`: Currently being implemented.
- `MIGRATED`: Implemented, tested, and verified in LambdaModels.
- `EXCLUDED (LambdaForge)`: Remains in LambdaForge (research infrastructure / orchestration / datasets / UI).
- `EXCLUDED (LambdaTrain)`: Deferred to LambdaTrain (training loops, general losses, metric accumulation, optimization).

---

## 1. Reusable Neural & Mathematical Operators

| Source Path & Symbol(s) | Purpose | Config Capabilities | Dependencies (Int / Ext) | Associated Tests | Scientific Ref | Proposed Destination | Status | Compatibility Notes |
|---|---|---|---|---|---|---|---|---|
| `nn/activations/base.py` (`Activation`) | Base `nn.Module` for activations | Subclass contract | `torch` | `test_nn_public_api.py`, `test_nn_component_catalog.py` | — | `lambdamodels.activations.base` | MIGRATED | Preserved |
| `nn/activations/rectifiers.py` (`ReLU`, `ReLU6`, `LeakyReLU`, `PReLU`, `ELU`, `SELU`, `CELU`) | Rectifier activations | Standard PyTorch params | `torch` | `test_nn_component_catalog.py` | — | `lambdamodels.activations.rectifiers` | MIGRATED | Preserved |
| `nn/activations/smooth.py` (`GELU`, `SiLU`, `Mish`, `Sigmoid`, `Tanh`, `Softplus`, `Softsign`, `Hardsigmoid`, `Hardswish`, `SquarePlus`, `Identity`) | Smooth activations | Standard params + `SquarePlus(beta)` | `torch` | `test_nn_component_catalog.py` | Barron (2021) SquarePlus | `lambdamodels.activations.smooth` | MIGRATED | Preserved |
| `nn/activations/periodic.py` (`Sine`, `Snake`) | Periodic activations | `w0`, `alpha` | `torch` | `test_nn_component_catalog.py`, `test_model_families.py` | Sitzmann et al. (2020); Ziyin et al. (2020) | `lambdamodels.activations.periodic` | MIGRATED | Preserved |
| `nn/activations/gated.py` (`GLU`, `ReGLU`, `GEGLU`, `SwiGLU`) | Gated linear unit activations | `dim` | `torch` | `test_nn_component_catalog.py` | Shazeer (2020) | `lambdamodels.activations.gated` | MIGRATED | Preserved |
| `nn/activations/sparse.py` (`Entmax15`, `Entmoid15`) | Sparse probability activations with custom backward | `dim` | `torch` | `test_entmax15_gradients.py`, `test_nn_component_catalog.py` | Peters et al. (2019) | `lambdamodels.activations.sparse` | MIGRATED | Exact autograd parity required |
| `nn/normalizations/*` (`Normalization`, `BatchNorm`, `LayerNorm`, `RMSNorm`, `GroupNorm`, `InstanceNorm`, `ChannelLayerNorm`, `L2Norm`, `ScaleNorm`, `IdentityNorm`) | Feature/channel normalization layers | `features` + norm-specific params | `torch` | `test_nn_component_catalog.py` | Zhang & Sennrich (2019); Nguyen & Salazar (2019) | `lambdamodels.normalizations.*` | MIGRATED | Preserves `Normalization(features, **kwargs)` contract |
| `nn/pooling/*` (`Pooling`, `MeanPooling`, `SumPooling`, `MaxPooling`, `MinPooling`, `ConcatMeanMaxPooling`, `MomentPooling`, `StatisticsPooling`, `LogSumExpPooling`, `SoftmaxPooling`, `GeneralizedMeanPooling`, `ProbabilityGeMPooling`, `AutoPool`, `NoisyOrPooling`, `TopKPooling`, `TopKMeanPooling`, `FractionalTopKMeanPooling`, `AttentionPooling`, `GatedAttentionPooling`, `MultiheadAttentionPooling`, `MultiHeadGatedAttentionPooling`) | Dense masked sequence/set pooling operators | Pooling-specific params + mask support | `torch` | `test_pooling.py`, `test_nn_component_catalog.py` | Ilse et al. (2018); McFee et al. (2018) | `lambdamodels.pooling.*` | MIGRATED | Preserved with mask semantics |
| `nn/pooling/sparse/*` (`SparsePooling`, `SparseMeanPooling`, `SparseSumPooling`, `SparseMaxPooling`, `SparseAttentionPooling`) | Sparse graph/bag pooling by batch index | `num_graphs` / attention params | `torch` | `test_pooling.py`, `test_graph_primitives.py` | — | `lambdamodels.pooling.sparse.*` | MIGRATED | Preserved |
| `nn/encodings/*` (`Encoding`, `SinusoidalPositionalEncoding`, `LearnedPositionalEncoding`, `RotaryPositionalEncoding`, `FourierFeatureEncoding`) | Positional & Fourier feature encodings | `dim`, `max_len`, `base`, `sigma` | `torch` | `test_nn_encodings_regularization.py` | Vaswani et al. (2017); Su et al. (2021); Tancik et al. (2020) | `lambdamodels.encodings.*` | MIGRATED | Preserved |
| `nn/regularization/*` (`Regularization`, `DropPath`, `FeatureDropout`, `GaussianNoise`) | Architectural regularization modules | `drop_prob`, `p`, `std` | `torch` | `test_nn_encodings_regularization.py` | Huang et al. (2016) | `lambdamodels.regularization.*` | MIGRATED | Preserved |
| `nn/distances/*` (`Distance`, `EuclideanDistance`, `SquaredEuclideanDistance`, `ManhattanDistance`, `MinkowskiDistance`, `ChebyshevDistance`, `CosineDistance`, `AngularDistance`, `MahalanobisDistance`) | Differentiable PyTorch vector distances | `p`, `eps`, `precision`/`cov_inv` | `torch` | `test_nn_component_catalog.py` | — | `lambdamodels.distances.*` | MIGRATED | Preserved |
| `nn/kernels/*` (`Kernel`, `RBFKernel`, `LaplacianKernel`, `PolynomialKernel`) | Differentiable PyTorch kernels | `lengthscale`/`gamma`, `degree`, `coef0` | `torch` | `test_nn_component_catalog.py` | — | `lambdamodels.kernels.*` | MIGRATED | Preserved |
| `nn/similarities/*` (`Similarity`, `CosineSimilarity`, `DotProductSimilarity`, `BilinearSimilarity`) | Differentiable PyTorch similarities | `eps`, `in_features` | `torch` | `test_nn_component_catalog.py` | — | `lambdamodels.similarities.*` | MIGRATED | Preserved |
| `nn/conformance/*` (`ArchitectureConformanceCase`, `ArchitectureConformancePack`, `ArchitectureConformanceResult`) | Architecture numerical/shape conformance harness | Case/pack definitions | `ImmutableJson.JsonResult` / `torch` | `test_nn_public_api.py` | — | `lambdamodels.conformance.*` | MIGRATED | Uses `lambdamodels.core.immutable.JsonResult` |
| `nn/ComponentRegistry.py` (`ComponentRegistry`) | Alias resolution for activations & normalizations | Alias registration | `plugins/*` | `test_nn_component_catalog.py`, `test_plugins.py` | — | `lambdamodels.registry` + compatibility `ComponentRegistry` | MIGRATED | Decoupled from `lambdaforge.plugins`; supports entry points |

---

## 2. Neural Architectures & Building Blocks

| Source Path & Symbol(s) | Purpose | Config Capabilities | Dependencies | Associated Tests | Scientific Ref | Proposed Destination | Status | Compatibility Notes |
|---|---|---|---|---|---|---|---|---|
| `nn/models/Model.py` (`Model`) | Base `nn.Module` with `predict`, `num_parameters`, `freeze`, `unfreeze`, `parameter_groups` | — | `torch` | `test_models.py` | — | `lambdamodels.models.base.NeuralModel` (aliased as `Model`) | MIGRATED | Native `nn.Module`; backward-compatible `Model` alias |
| `nn/models/MLP.py` (`MLP`) | Configurable MLP with per-layer activation/norm/dropout/residual | Full per-layer + shorthand + `hidden_layers` spec | `torch`, `ComponentRegistry` | `test_models.py`, `test_nn_component_catalog.py` | — | `lambdamodels.models.dense.MLP` | MIGRATED | Extended to support structured `hidden_layers` config in addition to original args |
| `nn/models/tabular/*` (`ResidualMLP`, `ResidualDenseBlock`, `AutoInt`, `DeepFM`, `FTTransformer`, `SAINT`, `TabNet`) | Tabular deep learning architectures | Feature cardinalities, blocks, attention/step params | `torch`, `Entmax15`/`Entmoid15` | `test_model_families.py`, `test_models.py` | Gorishniy et al. (2021); Song et al. (2019); Guo et al. (2017); Somepalli et al. (2021); Arik & Pfister (2021) | `lambdamodels.models.tabular.*` | MIGRATED | Preserved |
| `nn/models/Aggregation.py`, `BatchedKNN.py`, `ECMP.py`, `Scatter.py` | Graph/point-cloud primitives & ECMP | `k`, `aggr`, etc. | `torch` | `test_graph_primitives.py`, `test_graph_models.py` | — | `lambdamodels.layers.*` (re-exported in `models.graph`) | MIGRATED | Preserved |
| `nn/models/graph/*` (`GCN`, `GCNLayer`, `GAT`, `GATLayer`, `GIN`, `GINLayer`, `GraphSAGE`, `GraphSAGELayer`, `GraphEdgeData`, `GraphEdgeIndex`, `GraphNormalization`, `GraphReadout`, `GraphSelfLoopFill`, `validation`) | Core GNN architectures & graph utilities | Layers, heads, readout, self-loops, normalization | `torch`, `Scatter`, `pooling.sparse` | `test_graph_models.py`, `test_graph_operator_controls.py`, `test_v9_graph_components.py` | Kipf & Welling (2017); Veličković et al. (2018); Xu et al. (2019); Hamilton et al. (2017) | `lambdamodels.models.graph.*` | MIGRATED | Preserved |
| `nn/models/graph/message_passing/*` (`GINE`, `GINELayer`, `NNConv`, `NNConvLayer`, `PNA`, `PNALayer`, `PNAAggregator`, `DegreeScaler`, `RelationalGCN`, `RelationalGCNLayer`) | Advanced message-passing GNNs | Edge dims, aggregators, scalers, relations | `torch` | `test_pna.py`, `test_relational_gcn.py`, `test_v9_graph_components.py` | Hu et al. (2020); Gilmer et al. (2017); Corso et al. (2020); Schlichtkrull et al. (2018) | `lambdamodels.models.graph.message_passing.*` | MIGRATED | Preserved |
| `nn/models/graph/attention/*` (`GATv2`, `GATv2Layer`, `GraphTransformer`, `GraphTransformerLayer`, `StructuralGraphTransformer`, `StructuralGraphTransformerLayer`, `GraphStructuralEncoding`) | Graph attention & transformer architectures | Heads, structural encodings (RWSE/LapPE), edge bias | `torch`, optional `scipy` | `test_gatv2.py`, `test_graph_transformer.py`, `test_v9_graph_components.py` | Brody et al. (2022); Dwivedi & Bresson (2021) | `lambdamodels.models.graph.attention.*` | MIGRATED | Preserved |
| `nn/models/graph/equivariant/*` (`EGNN`, `EGNNLayer`, `GVP`, `GVPGNN`, `GVPGNNLayer`, `PaiNN`, `PaiNNLayer`, `TensorFieldNetwork`, `EquivariantOutputMode`, `EquivariantTensorAdapter`, `VectorDropout`) | E(n)/SE(3)/SO(3)-equivariant GNNs | Scalar/vector dims, radial basis, output modes | `torch` | `test_equivariant_graph_models.py`, `test_v9_graph_components.py` | Satorras et al. (2021); Jing et al. (2021); Schütt et al. (2021); Thomas et al. (2018) | `lambdamodels.models.equivariant.*` | MIGRATED | Preserves equivariance & invariance tests |
| `nn/models/graph/geometric/*` (`SchNet`, `SchNetLayer`, `DimeNet`, `DimeNetBasis`, `DimeNetInteraction`, `DimeNetPlusPlusInteraction`, `GaussianRadialBasis`, `SineRadialBasis`, `CosineCutoff`, `GraphTriplets`, `edge_geometry`) | 3D geometric GNNs & radial/angular bases | Cutoff, num_radial, num_spherical, triplets | `torch`, optional `scipy` | `test_equivariant_graph_models.py`, `test_v9_graph_components.py` | Schütt et al. (2017); Gasteiger et al. (2020) | `lambdamodels.models.equivariant.geometric.*` (re-exported in `equivariant` & `layers`) | MIGRATED | Preserved |
| `nn/models/vision/*` (`CNN2D`, `ResNet2D`, `ResidualBlock2D`, `UNet2D`, `ConvNeXt2D`, `ConvNeXtBlock2D`, `MobileNetV2`, `InvertedResidualBlock2D`, `VisionTransformer2D`, `VisionTransformerOutputMode`, `PatchRemainderPolicy`, `FeaturePyramidNetwork2D`, `HierarchicalBackbone2D`) | 2D vision architectures & blocks | Channels, blocks, patch size, output mode | `torch` | `test_models.py`, `test_model_families.py` | He et al. (2016); Ronneberger et al. (2015); Liu et al. (2022); Sandler et al. (2018); Dosovitskiy et al. (2021); Lin et al. (2017) | `lambdamodels.models.vision.*` | MIGRATED | Preserved |
| `nn/models/sequence/*` (`RNNModel`, `GRUModel`, `LSTMModel`, `TemporalConvNet`, `TemporalBlock1D`, `ConformerModel`, `TransformerEncoderModel`, `TransformerDecoderModel`, `TransformerSeq2Seq`, `StateSpaceAdapter`, `PositionalEncodingType`, `SequenceOutput`, `SequenceOutputMode`) | Sequence & time-series models | Hidden/layers/heads/output mode/masking | `torch`, `encodings` | `test_model_families.py`, `test_models.py` | Bai et al. (2018); Gulati et al. (2020); Vaswani et al. (2017) | `lambdamodels.models.sequence.*` | MIGRATED | Preserved |
| `nn/models/sets/*` (`DeepSets`, `SetTransformer`) | Permutation-invariant/equivariant set models | Induced points, heads, pooling | `torch` | `test_model_families.py` | Zaheer et al. (2017); Lee et al. (2019) | `lambdamodels.models.sets.*` | MIGRATED | Preserved |
| `nn/models/trees/*` (`GRANDE`, `GradTree`, `NODE`, `ObliviousDecisionTree`) | Differentiable neural decision trees | Depth, num_trees, temperature, entmax | `torch`, `Entmax15`/`Entmoid15` | `test_tree_models.py` | Popov et al. (2020); Marton et al. (2024) | `lambdamodels.models.trees.*` | MIGRATED | Remains native PyTorch `nn.Module` |
| `nn/models/composition/*` (`AutoEncoder`, `VariationalAutoEncoder`, `EnsembleModel`, `EnsembleReduction`, `MixtureOfExperts`, `MultiTaskModel`, `SiameseModel`, `SiameseMerge`) | Model composition & latent architectures | Submodules, merge/reduction/gating modes | `torch` | `test_composition_models.py` | Kingma & Welling (2014) | `lambdamodels.models.composition.*` | MIGRATED | Preserved |
| `nn/models/generative/*` (`GaussianDiffusion`, `DiffusionSchedule`, `VectorQuantizedAutoEncoder`) | Generative models & schedules | Timesteps, beta schedule, codebook size | `torch` | `test_composition_models.py`, `test_model_families.py` | Ho et al. (2020); van den Oord et al. (2017) | `lambdamodels.models.generative.*` | MIGRATED | Preserved |
| `nn/models/implicit/SIREN.py` (`SIREN`) | Implicit neural representation | `w0`, `w0_initial`, hidden layers | `torch`, `Sine` | `test_model_families.py` | Sitzmann et al. (2020) | `lambdamodels.models.scientific.SIREN` | MIGRATED | Preserved |
| `nn/models/scientific/*` (`DeepONet`, `FourierNeuralOperator1D`, `NeuralODE`, `NeuralCDE`, `ODEMethod`) | Scientific ML & operator learning | Modes, ODE solver, branch/trunk nets | `torch` | `test_model_families.py` | Lu et al. (2021); Li et al. (2021); Chen et al. (2018); Kidger et al. (2020) | `lambdamodels.models.scientific.*` | MIGRATED | Preserved |

---

## 3. Clustering, Optimal Transport, Topology, Uncertainty, Preprocessing & Classical Estimators

| Source Path & Symbol(s) | Purpose | Config Capabilities | Dependencies | Associated Tests | Scientific Ref | Proposed Destination | Status | Compatibility Notes |
|---|---|---|---|---|---|---|---|---|
| `clustering/*` (`Clusterer`, `ClusteringResult`, `ClusterCapabilities`, `StabilityResult`, `KMeans`, `MiniBatchKMeans`, `Agglomerative`, `DBSCAN`, `HDBSCAN`, `diagnostics`, `metrics`, `backend`, `base`, `_types`) | Non-differentiable clustering algorithms, normalized results & diagnostics | Algorithm params, distance metrics, precomputed matrices | `numpy`, `scikit-learn` (optional) | `test_clustering.py`, `test_clustering_diagnostics.py`, `test_precomputed_clustering.py` | — | `lambdamodels.clustering.*` | MIGRATED | Preserves non-differentiable boundary & capability metadata |
| `distances/*` (`StructuredMeasure`, `FusedGromovWassersteinDistance`, `FGWResult`, `FGWBarycenter`, `FGWBarycenterResult`, `FGWMatrixBuilder`, `FGWMatrixBlock`, `FGWMatrixResult`, `matrix_identity`, `validation`) | Fused Gromov-Wasserstein optimal transport, barycenters & bounded block matrices | `alpha`, solver options, `block_size`, `max_memory_bytes`, `error_policy`, `threads` | `numpy`, `scipy`, `POT` (optional), `threadpoolctl` | `test_fused_gromov_wasserstein.py`, `test_fgw_barycenter.py`, `test_fgw_matrix.py`, `test_fgw_optional_backend.py`, `test_fgw_block_resume.py` | Vayer et al. (2019/2020) | `lambdamodels.optimal_transport.*` | MIGRATED | Decoupled from `Work.resume_map`; introduces neutral `BlockStore` / progress callback protocol |
| `topology/*` (`MergeTree`, `SuperlevelMergeTree`, `Branch`, `MergeEvent`, `StableRegion`, `StableRegionSelector`, `RegionSelection`, `overlap`, `portable`) | Superlevel merge trees & stable region selection | Filtration, persistence/size thresholds, overlap metrics | `numpy` | `test_superlevel_merge_tree.py`, `test_stable_regions.py` | — | `lambdamodels.topology.*` | MIGRATED | Decoupled from `work.models.atomic_json`; uses `lambdamodels.core.immutable.atomic_json` |
| `nn/uncertainty/*` (`TemperatureScaler`, `ConformalPredictionInterval`) | Post-hoc calibration & conformal intervals | Bounds, miscoverage `alpha` | `torch` | `test_nn_component_catalog.py` | Guo et al. (2017); Lei et al. (2018) | `lambdamodels.uncertainty.*` | MIGRATED | Preserved |
| `stats/*` (`EmpiricalNullCalibrator`, `CalibrationResult`, `bootstrap_statistic`, `bootstrap_quantile`, `BootstrapResult`) | Empirical null rank calibration & grouped/stratified bootstrap | `tail`, `alpha`, `group_ids`, `strata`, `seed` | `numpy` | `test_empirical_null.py` | — | `lambdamodels.uncertainty.*` | MIGRATED | Standalone scientific calibration & uncertainty diagnostics |
| `data/CategoricalFeatureEncoder.py` (`CategoricalFeatureEncoder`) | Deterministic zero-based categorical encoder with unknown bucket | Fit/transform, `state_dict`/`load_state_dict` | `numpy` (optional `torch` output) | `test_data_adapters.py` | — | `lambdamodels.preprocessing.categorical` | MIGRATED | Made usable without PyTorch (returns numpy or torch tensor via `return_tensors`) |
| `etl/TrainStandardizer.py` (`TrainStandardizer`) | Leakage-proof train/fold-scoped standardizer with portable JSON state | `fold`, `ids`, `splits` | `numpy`, `ContractError` | `test_etl_operations.py` | — | `lambdamodels.preprocessing.scalers` | MIGRATED | Preserves strict train-only leakage checks without LambdaForge Work imports |
| `estimators/SklearnEstimator.py` (`SklearnEstimator`) | Mature classical scikit-learn estimator wrapper with explicit seed/threads & skops persistence | `algorithm`, `parameters`, `seed`, `threads` | `scikit-learn` (optional), `skops` (optional), `threadpoolctl` | `test_operation_catalog.py` | — | `lambdamodels.models.classical.*` | MIGRATED | Extended with linear/logistic, extra trees, and optional XGBoost/LightGBM/CatBoost adapters |
| `catalog/OperationCatalog.py`, `ComponentFactory.py`, `catalog/errors.py` | Component discovery, validation, factory | Metadata-only discovery | `jsonschema` | `test_operation_catalog.py` | — | `lambdamodels.registry.*` & `lambdamodels.core.errors` | MIGRATED | Evolved into unified `ComponentCatalog` with schema generation |
| `LazyExports.py`, `ImmutableJson.py` | Lazy module exports & immutable JSON containers | — | stdlib | `test_immutable_json.py` | — | `lambdamodels.core.lazy`, `lambdamodels.core.immutable` | MIGRATED | Cleanly ported to `lambdamodels.core` |

---

## 4. Deliberate Extensions (New in LambdaModels)

| Component | Purpose | Backend | Destination | Status |
|---|---|---|---|---|
| Unified Configuration & Schema System (`ComponentSpec`, `MLPConfig`, `HiddenLayerConfig`, YAML/JSON loader, codecs) | Direct Python, typed dataclass, and declarative YAML/JSON construction from one canonical validator | stdlib + optional `PyYAML` | `lambdamodels.config.*` | MIGRATED |
| Classical Estimators Baseline (`LinearRegression`, `Ridge`, `Lasso`, `LogisticRegression`, `DecisionTree*`, `RandomForest*`, `ExtraTrees*`, `GradientBoosting*`, `SVC`, `SVR`, plus optional `XGBoost`, `LightGBM`, `CatBoost` adapters) | Full classical ML coverage usable without PyTorch | `scikit-learn` / boosting (optional) | `lambdamodels.models.classical.*` | MIGRATED |
| Extended Preprocessing Subsystem (`SimpleImputer`, `KNNImputer`, `IterativeImputer`, `StandardScaler`, `MinMaxScaler`, `RobustScaler`, `OrdinalEncoder`, `OneHotEncoder`, `Log1pTransformer`, `PowerTransformer`, `QuantileTransformer`, `PCATransformer`, `VarianceThresholdSelector`, `SelectKBestSelector`, `PreprocessingPipeline`) | Coherent train/transform-separated preprocessing usable without PyTorch | `numpy`, `scikit-learn` (optional) | `lambdamodels.preprocessing.*` | MIGRATED |
| Safe Persistence Layer (`save_neural_model`/`load_neural_model`, `save_classical_model`/`load_classical_model`, `save_stateful_component`/`load_stateful_component`) | Separate config from learned state; `safetensors`/`weights_only=True` for torch, `skops` explicit trust for sklearn, JSON for stateful math components | stdlib / optional `torch`, `safetensors`, `skops` | `lambdamodels.persistence.*` | MIGRATED |

---

## 5. Components Explicitly Remaining Outside LambdaModels

| Source Path | Current Responsibility | Status | Justification |
|---|---|---|---|
| `work/*` | Work, Execution, Run, Attempt, Job, Study, recovery, resume_map, ResultStore | `EXCLUDED (LambdaForge)` | Research orchestration & execution lifecycle belong in LambdaForge. |
| `hpo/*` | Parameter spaces, adaptive HPO, BoTorch provider, scientific designs, sweeps | `EXCLUDED (LambdaForge)` | Experimental budget allocation & HPO belong in LambdaForge. |
| `controlplane/*` | SSH, SLURM, fleets, queues, GPU grants, resource scheduling, remote mirrors | `EXCLUDED (LambdaForge)` | Cluster & distributed resource management belong in LambdaForge. |
| `data/*` (except `CategoricalFeatureEncoder.py`) | DatasetRegistry, replication, transfers, caching, SampleDataset, identity providers | `EXCLUDED (LambdaForge)` | Managed dataset registries, versioning & transfers belong in LambdaForge. |
| `etl/*` (except `TrainStandardizer.py`) | CSV/SQL I/O, downloads, record partitioning, table preview | `EXCLUDED (LambdaForge)` | Data pipeline I/O & ETL orchestration belong in LambdaForge. |
| `tui/*`, `cli/*`, `agents/*`, `analysis/*`, `tracking/*`, `observability/*`, `products/*`, `storage/*`, `diagnostics/*`, `configuration/*`, `reproducibility/*`, `runtime/*`, `execution/*`, `experiments/*`, `integrations/*`, `schemas/*` | Textual UI, CLI, MCP agents, HTML study reports, MLflow/W&B tracking, run provenance | `EXCLUDED (LambdaForge)` | Infrastructure, UI, and experiment management belong in LambdaForge. |
| `training/*` | LightningModule, LightningRunner, callbacks, checkpoint policies, JTT orchestration | `EXCLUDED (LambdaTrain)` | Neural training loops, callbacks, and Lightning integration belong in LambdaTrain. |
| `nn/losses/*` | Training loss modules (`CrossEntropyLoss`, `DiceLoss`, `FocalLoss`, `InfoNCELoss`, `VAELoss`, etc.) | `EXCLUDED (LambdaTrain)` | General training loss functions belong in LambdaTrain. |
| `metrics/*` | Training/evaluation streaming & batch metric accumulators | `EXCLUDED (LambdaTrain)` | Training-oriented metric accumulation belongs in LambdaTrain. |
| `evaluation/*` | Cross-validation fold splitting & group assignment | `EXCLUDED (LambdaTrain)` | Evaluation splitting & CV orchestration belong in LambdaTrain. |


---

## 6. Documented Intentional Improvements & Compatibility Fixes

1. **`RMSNorm` PyTorch 2.3 Compatibility Fix**: `LambdaForge`'s `RMSNorm` accessed `vars(nn)["RMSNorm"]`, which raises `KeyError` on PyTorch 2.3.x (`torch.nn.RMSNorm` was added in PyTorch 2.4) despite declaring `torch>=2.3`. `LambdaModels` delegates to `torch.nn.RMSNorm` when available and provides a mathematically identical pure-PyTorch fallback with matching `norm.weight` `state_dict` keys on PyTorch 2.3.x. Covered by regression tests.
2. **`FGWMatrixBuilder` Decoupling**: Removed `lambdaforge.work.Work` / `resume_map` coupling and introduced the neutral `FGWBlockStore` protocol (`get`/`put`), `InMemoryBlockStore`, and `progress_callback(completed, total)`. Preserves exact SHA-256 block validation, numerical identity digests, symmetry, and bounded-memory workspace checks.
3. **Optional PyTorch Across Non-Neural Domains**: `clustering`, `preprocessing`, `models.classical`, `topology`, `uncertainty.EmpiricalNullCalibrator`, `uncertainty.bootstrap_statistic`, `config`, and `registry` all operate with zero PyTorch imports when PyTorch is not installed, while still accepting detached `torch.Tensor` inputs and `lambdamodels.distances.Distance` objects where supported when PyTorch is present.
4. **Unified Configuration System**: `MLP` supports direct Python shorthand (100% compatible with LambdaForge), typed `MLPConfig`/`HiddenLayerConfig`, and declarative YAML/JSON per-layer specs through one canonical validator.
5. **MergeTree Schema Interoperability**: `MergeTree.to_dict()` emits `"lambdamodels-superlevel-merge-tree:1"`, while `MergeTree.from_dict()` accepts both `"lambdamodels-superlevel-merge-tree:1"` and `"lambdaforge-superlevel-merge-tree:1"` for seamless artifact migration.

---

## 7. Verification Evidence & Environment Boundaries

- **Verified against real `LambdaForge` (`4b749b24c750b5a99bca0695141ef93a0749817d`)** in `LambdaForge/.venv` (Python 3.10.20, PyTorch 2.3.1, scikit-learn 1.7.2, SciPy 1.15.3, jsonschema 4.26.0): full test suite including `tests/test_parity_with_lambdaforge.py` (MLP, GCN, Entmax15, RMSNorm, TrainStandardizer, CategoricalFeatureEncoder, SuperlevelMergeTree, EmpiricalNullCalibrator, SklearnEstimator).
- **Verified against real POT and `safetensors`** in `wisdom` (Python 3.11.16, PyTorch 2.13.0, scikit-learn 1.9.0, POT 0.9.7.post1, safetensors 0.8.0): Fused Gromov-Wasserstein distance, FGW barycenter, bounded-memory `FGWMatrixBuilder`, `KMedoids` on FGW distance matrices, and `safetensors` persistence with shared-tensor deduplication.
- **Not verified locally due to unavailable optional packages/hardware** (covered by optional extras and CI where applicable): `skops` classical persistence round-trip, optional `xgboost`/`lightgbm`/`catboost` boosting adapters, and CUDA GPU execution.
