from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SpatioTemporalGraphBatch:
    """Model-neutral tensor contract for one or more graph forecast windows."""

    node_features: torch.Tensor
    edge_index: torch.Tensor
    edge_type: torch.Tensor
    target_node_index: torch.Tensor
    num_edge_types: int = 3
    edge_weight: torch.Tensor | None = None
    batch: torch.Tensor | None = None
    target: torch.Tensor | None = None
    cell_index: torch.Tensor | None = None
    time_index: torch.Tensor | None = None
    target_lag_features: torch.Tensor | None = None
    persistence_lag: torch.Tensor | None = None
    graph_features: torch.Tensor | None = None
