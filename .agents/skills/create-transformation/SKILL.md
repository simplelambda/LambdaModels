---
name: create-transformation
description: Add a reproducible tensor, geometric, or structured graph transformation in LambdaModels with correspondence tracking and strict RNG propagation.
---

# Skill: Create a Transformation

## When to Use
Use this skill when adding a masking, geometric, or structured graph transform in `src/lambdamodels/transforms/`.

## Required Architecture & Contracts
1. **Subclass `_StochasticTransform`** (`src/lambdamodels/transforms/__init__.py`) for any stochastic transform:
   - Use per-instance `np.random.Generator` seeded via `seed=...`; never mutate global NumPy or PyTorch RNG state.
   - Support per-call `seed=...` and `generator=...` (`np.random.Generator` or `torch.Generator`) via `_resolve_rng` / `_resolve_torch_generator` (which reject unsupported generator types explicitly).
2. **Composable `TransformResult` contract**:
   - Accept either raw data (`Tensor`/`ndarray`/`GraphData`) or `TransformResult`.
   - Return `res.merge(...)` preserving `original_data`, `provenance`, `history_masks`, and `correspondence`.
3. **Structural graph transforms**:
   - Update `node_current_to_original`, `node_original_to_current`, `edge_current_to_original`, and `edge_original_to_current` in `correspondence` by composing with any prior correspondence.
   - Invalidate stale geometric metadata (`_STALE_GEOMETRIC_KEYS`) whenever coordinates or topology change.
4. **No broad `except TypeError:` retry**: rely on explicit signature dispatch.

## Steps
1. Implement the transform in `src/lambdamodels/transforms/__init__.py` and add to `__all__`.
2. Test NumPy and PyTorch inputs, multi-step composition with `ComposeTransforms`/`RandomApply`/`RandomChoice`, correspondence invariants, and determinism under both `np.random.Generator` and `torch.Generator`.
