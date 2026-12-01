---
name: create-clustering-algorithm
description: Add a clustering algorithm in LambdaModels with explicit geometry/distance constraints, bounded pairwise memory, and normalized ClusteringResult outputs.
---

# Skill: Create a Clustering Algorithm

## When to Use
Use this skill when adding a clustering algorithm under `src/lambdamodels/clustering/algorithms/`.

## Required Architecture & Contracts
1. **Return `ClusteringResult`** (`src/lambdamodels/clustering/base.py`) with normalized integer labels (`-1` for noise), metadata, and optional centers/medoids.
2. **Validate geometry compatibility statically**: if the algorithm requires Euclidean geometry (like K-Means or Ward linkage), reject non-Euclidean distances explicitly in both the constructor and `src/lambdamodels/config/validators.py`.
3. **Bound pairwise distance memory**: respect `max_pairwise_bytes` when materializing dense `(N, N)` distance matrices.
4. **Lazy imports**: never import `torch` or `sklearn` at module top level; use `src/lambdamodels/clustering/backend.py`.
5. **Honest serializability**: set `serializable=False` in `ComponentDescriptor` unless a verified fitted-state persistence round-trip is implemented.

## Steps
1. Implement the algorithm in `src/lambdamodels/clustering/algorithms/<AlgorithmName>.py` and export lazily from `src/lambdamodels/clustering/__init__.py`.
2. Add explicit numeric/enum constraints in `tools/generate_builtin_schemas.py` (`_EXPLICIT_CONSTRAINTS`) and `src/lambdamodels/config/validators.py`.
3. Register in `src/lambdamodels/registry/builtins.py` (`category="clustering"`) and regenerate `builtin_schemas.json`.
4. Add determinism, invalid-parameter, and clustering-quality tests.
