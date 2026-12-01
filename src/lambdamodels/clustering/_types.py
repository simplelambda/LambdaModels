"""Shared array input type alias for clustering (PyTorch optional)."""

from __future__ import annotations

from typing import Any, TypeAlias

import numpy as np

ArrayInput: TypeAlias = np.ndarray | Any
