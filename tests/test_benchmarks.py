"""Representative CPU performance benchmarks for computationally expensive components."""

from __future__ import annotations

import time

import numpy as np
import pytest


@pytest.mark.benchmark
def test_representative_cpu_benchmarks() -> None:
    torch = pytest.importorskip("torch")
    from lambdamodels.clustering import KMeans
    from lambdamodels.models import EGNN, GCN, MLP
    from lambdamodels.topology import SuperlevelMergeTree

    torch.manual_seed(0)

    # 1. MLP forward/backward
    mlp = MLP(64, 16, hidden=[128, 128], activation="gelu", normalization="layer_norm")
    x = torch.randn(64, 64)
    t0 = time.perf_counter()
    for _ in range(10):
        mlp(x).sum().backward()
    mlp_ms = (time.perf_counter() - t0) * 100.0
    assert mlp_ms < 5000.0

    # 2. GCN & EGNN
    gx = torch.randn(100, 32)
    pos = torch.randn(100, 3)
    src = torch.arange(100)
    dst = (src + 1) % 100
    ei = torch.stack([torch.cat([src, dst]), torch.cat([dst, src])], dim=0)
    batch = torch.zeros(100, dtype=torch.long)

    gcn = GCN(32, 8, hidden_channels=[32])
    t0 = time.perf_counter()
    gcn(gx, ei).sum().backward()
    assert (time.perf_counter() - t0) < 5.0

    egnn = EGNN(32, 8, hidden_channels=[32])
    t0 = time.perf_counter()
    egnn(gx, ei, pos).sum().backward()
    assert (time.perf_counter() - t0) < 5.0

    # 3. SuperlevelMergeTree on 1000-node chain
    n = 1000
    vals = np.sin(np.linspace(0, 20, n))
    edges = np.column_stack([np.arange(n - 1), np.arange(1, n)])
    t0 = time.perf_counter()
    tree = SuperlevelMergeTree().fit(vals, edges)
    assert len(tree.events) > 0 and (time.perf_counter() - t0) < 5.0

    # 4. KMeans on 500x16
    rng = np.random.default_rng(0)
    data = rng.normal(size=(500, 16))
    t0 = time.perf_counter()
    res = KMeans(n_clusters=5, seed=0).cluster(data)
    assert res.n_clusters == 5 and (time.perf_counter() - t0) < 5.0
