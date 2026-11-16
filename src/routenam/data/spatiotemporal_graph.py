from __future__ import annotations

import torch

from routenam.graph_data import SpatioTemporalGraphBatch


SELF_EDGE = 0
SPATIAL_EDGE = 1
TEMPORAL_EDGE_START = 2


def concat_spatiotemporal_graph_batches(graphs: list[SpatioTemporalGraphBatch]) -> SpatioTemporalGraphBatch:
    """Concatenate disjoint graph windows into one batched graph."""

    if not graphs:
        raise ValueError("Cannot concatenate an empty graph list")
    num_edge_types = int(graphs[0].num_edge_types)
    if any(int(graph.num_edge_types) != num_edge_types for graph in graphs):
        raise ValueError("All graph batches must use the same num_edge_types")

    node_offsets = []
    total_nodes = 0
    for graph in graphs:
        node_offsets.append(total_nodes)
        total_nodes += int(graph.node_features.size(0))

    def _cat_optional(name: str, *, dim: int = 0):
        values = [getattr(graph, name) for graph in graphs]
        if all(value is None for value in values):
            return None
        if any(value is None for value in values):
            raise ValueError(f"Cannot concatenate graph batches with mixed {name} presence")
        return torch.cat(values, dim=dim)

    edge_index = torch.cat(
        [graph.edge_index + int(offset) for graph, offset in zip(graphs, node_offsets)],
        dim=1,
    )
    target_node_index = torch.cat(
        [graph.target_node_index + int(offset) for graph, offset in zip(graphs, node_offsets)],
        dim=0,
    )
    edge_weights = [graph.edge_weight for graph in graphs]
    if all(weight is None for weight in edge_weights):
        edge_weight = None
    elif any(weight is None for weight in edge_weights):
        filled = []
        for graph, weight in zip(graphs, edge_weights):
            if weight is None:
                filled.append(torch.ones(graph.edge_type.numel(), device=graph.edge_type.device, dtype=torch.float32))
            else:
                filled.append(weight)
        edge_weight = torch.cat(filled, dim=0)
    else:
        edge_weight = torch.cat(edge_weights, dim=0)

    batch_parts = []
    batch_offset = 0
    for graph in graphs:
        if graph.batch is None:
            batch = torch.full(
                (graph.node_features.size(0),),
                batch_offset,
                device=graph.node_features.device,
                dtype=torch.long,
            )
            batch_offset += 1
        else:
            batch = graph.batch.to(device=graph.node_features.device, dtype=torch.long) + batch_offset
            batch_offset += int(graph.batch.max().item()) + 1 if graph.batch.numel() else 0
        batch_parts.append(batch)

    graph_features = None
    graph_feature_values = [graph.graph_features for graph in graphs]
    if not all(value is None for value in graph_feature_values):
        if any(value is None for value in graph_feature_values):
            raise ValueError("Cannot concatenate graph batches with mixed graph_features presence")
        graph_features = torch.stack(graph_feature_values, dim=0)

    return SpatioTemporalGraphBatch(
        node_features=torch.cat([graph.node_features for graph in graphs], dim=0),
        edge_index=edge_index,
        edge_type=torch.cat([graph.edge_type for graph in graphs], dim=0),
        target_node_index=target_node_index,
        num_edge_types=num_edge_types,
        edge_weight=edge_weight,
        batch=torch.cat(batch_parts, dim=0),
        target=_cat_optional("target"),
        cell_index=_cat_optional("cell_index"),
        time_index=_cat_optional("time_index"),
        target_lag_features=_cat_optional("target_lag_features"),
        persistence_lag=_cat_optional("persistence_lag"),
        graph_features=graph_features,
    )


def build_grid_spatiotemporal_graph(
    demand: torch.Tensor,
    supply: torch.Tensor,
    additional: torch.Tensor,
    target: torch.Tensor | None = None,
    *,
    static_spatial: torch.Tensor | None = None,
    temporal_lags: int = 1,
    include_temporal_reverse_edges: bool = False,
    target_lag_feature_count: int = 0,
    lag_demand_mean: float | torch.Tensor | None = None,
    lag_demand_std: float | torch.Tensor | None = None,
) -> SpatioTemporalGraphBatch:
    """Convert citywide tensors into a graph batch.

    Args:
        demand: Tensor ``[B,T,R,C]``.
        supply: Tensor ``[B,T,R,C]``.
        additional: Tensor ``[B,A]`` repeated onto all nodes in each graph.
        target: Optional demand target ``[B,1,R,C]`` or ``[B,R,C]``.
        static_spatial: Optional tensor ``[F,R,C]`` or ``[B,F,R,C]`` repeated over time,
            or temporal maps ``[B,T,F,R,C]`` aligned with the input history.

    Nodes are cell-time observations. Edges are self, 4-neighbor spatial edges
    within each time slice, and temporal same-cell edges. ``temporal_lags`` adds
    direct skip edges from ``t-lag`` to ``t`` so target nodes can attend to more
    than the immediate predecessor without relying on many GNN layers. Reverse
    temporal edges are optional and only connect observed history nodes.
    """

    if demand.shape != supply.shape:
        raise ValueError(f"demand and supply must have equal shape, got {demand.shape} and {supply.shape}")
    if demand.dim() != 4:
        raise ValueError(f"Expected demand [B,T,R,C], got {tuple(demand.shape)}")
    if additional.dim() != 2 or additional.size(0) != demand.size(0):
        raise ValueError(f"Expected additional [B,A], got {tuple(additional.shape)}")

    batch_size, timesteps, rows, cols = demand.shape
    temporal_lags = max(1, min(int(temporal_lags), max(timesteps - 1, 1)))
    target_lag_feature_count = max(0, int(target_lag_feature_count))
    temporal_edge_types = temporal_lags * (2 if include_temporal_reverse_edges else 1)
    num_edge_types = TEMPORAL_EDGE_START + temporal_edge_types
    device = demand.device
    dtype = demand.dtype
    cells = rows * cols
    nodes_per_graph = timesteps * cells
    static_maps = _prepare_static_spatial_features(
        static_spatial,
        batch_size=batch_size,
        timesteps=timesteps,
        rows=rows,
        cols=cols,
        device=device,
        dtype=dtype,
    )

    node_features = []
    batch = []
    cell_index = []
    time_index = []
    target_node_index = []
    target_lag_features = []
    persistence_lags = []

    row_coord = torch.arange(rows, device=device, dtype=dtype).repeat_interleave(cols)
    col_coord = torch.arange(cols, device=device, dtype=dtype).repeat(rows)
    row_coord = row_coord / max(rows - 1, 1)
    col_coord = col_coord / max(cols - 1, 1)

    for b in range(batch_size):
        static_features = None
        temporal_static_features = None
        if static_maps is not None and static_maps.dim() == 4:
            static_features = static_maps[b].reshape(static_maps.size(1), cells).T
        elif static_maps is not None:
            temporal_static_features = static_maps[b]
        for t in range(timesteps):
            time_coord = torch.full((cells,), t / max(timesteps - 1, 1), device=device, dtype=dtype)
            add = additional[b].to(device=device, dtype=dtype).view(1, -1).expand(cells, -1)
            feature_parts = [
                demand[b, t].reshape(cells, 1),
                supply[b, t].reshape(cells, 1),
                row_coord.view(cells, 1),
                col_coord.view(cells, 1),
                time_coord.view(cells, 1),
                add,
            ]
            if static_features is not None:
                feature_parts.append(static_features)
            elif temporal_static_features is not None:
                feature_parts.append(temporal_static_features[t].reshape(temporal_static_features.size(1), cells).T)
            features = torch.cat(feature_parts, dim=1)
            node_features.append(features)
            batch.append(torch.full((cells,), b, device=device, dtype=torch.long))
            cell_index.append(torch.arange(cells, device=device, dtype=torch.long))
            time_index.append(torch.full((cells,), t, device=device, dtype=torch.long))
        base = b * nodes_per_graph
        target_node_index.append(base + (timesteps - 1) * cells + torch.arange(cells, device=device, dtype=torch.long))
        lag_demand = _inverse_normalize_lag_demand(
            demand[b], lag_demand_mean, lag_demand_std
        )
        persistence_lags.append(lag_demand[-1].reshape(-1))
        if target_lag_feature_count > 0:
            target_lag_features.append(_target_lag_features(lag_demand, target_lag_feature_count))

    edge_sources = []
    edge_targets = []
    edge_types = []
    base_spatial_sources, base_spatial_targets = _grid_spatial_edges(rows, cols, device)

    for b in range(batch_size):
        graph_base = b * nodes_per_graph
        for t in range(timesteps):
            time_base = graph_base + t * cells
            local = time_base + torch.arange(cells, device=device, dtype=torch.long)
            edge_sources.append(local)
            edge_targets.append(local)
            edge_types.append(torch.full((cells,), SELF_EDGE, device=device, dtype=torch.long))

            edge_sources.append(time_base + base_spatial_sources)
            edge_targets.append(time_base + base_spatial_targets)
            edge_types.append(torch.full((base_spatial_sources.numel(),), SPATIAL_EDGE, device=device, dtype=torch.long))

            for lag in range(1, temporal_lags + 1):
                if t + lag >= timesteps:
                    continue
                lagged_local = graph_base + (t + lag) * cells + torch.arange(cells, device=device, dtype=torch.long)
                edge_sources.append(local)
                edge_targets.append(lagged_local)
                edge_types.append(
                    torch.full((cells,), _forward_temporal_edge_type(lag), device=device, dtype=torch.long)
                )
                if include_temporal_reverse_edges:
                    edge_sources.append(lagged_local)
                    edge_targets.append(local)
                    edge_types.append(
                        torch.full(
                            (cells,),
                            _reverse_temporal_edge_type(lag, temporal_lags),
                            device=device,
                            dtype=torch.long,
                        )
                    )

    graph_target = None
    if target is not None:
        if target.dim() == 4:
            target = target[:, 0]
        if target.shape != (batch_size, rows, cols):
            raise ValueError(f"Expected target [B,R,C] or [B,1,R,C], got {tuple(target.shape)}")
        graph_target = target.reshape(batch_size * cells).to(device=device, dtype=dtype)

    return SpatioTemporalGraphBatch(
        node_features=torch.cat(node_features, dim=0),
        edge_index=torch.stack((torch.cat(edge_sources), torch.cat(edge_targets)), dim=0),
        edge_type=torch.cat(edge_types),
        target_node_index=torch.cat(target_node_index),
        num_edge_types=num_edge_types,
        batch=torch.cat(batch),
        target=graph_target,
        cell_index=torch.cat(cell_index),
        time_index=torch.cat(time_index),
        target_lag_features=torch.cat(target_lag_features, dim=0) if target_lag_features else None,
        persistence_lag=torch.cat(persistence_lags, dim=0),
    )


def _prepare_static_spatial_features(
    static_spatial: torch.Tensor | None,
    *,
    batch_size: int,
    timesteps: int,
    rows: int,
    cols: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor | None:
    if static_spatial is None:
        return None
    if static_spatial.dim() == 3:
        if static_spatial.shape[1:] != (rows, cols):
            raise ValueError(f"Expected static_spatial [F,{rows},{cols}], got {tuple(static_spatial.shape)}")
        static_spatial = static_spatial.unsqueeze(0).expand(batch_size, -1, -1, -1)
    elif static_spatial.dim() == 4:
        if static_spatial.size(0) != batch_size or static_spatial.shape[2:] != (rows, cols):
            raise ValueError(
                f"Expected static_spatial [B,F,{rows},{cols}], got {tuple(static_spatial.shape)}"
            )
    elif static_spatial.dim() == 5:
        if (
            static_spatial.size(0) != batch_size
            or static_spatial.size(1) != timesteps
            or static_spatial.shape[-2:] != (rows, cols)
        ):
            raise ValueError(
                f"Expected static_spatial [B,{timesteps},F,{rows},{cols}], got {tuple(static_spatial.shape)}"
            )
    else:
        raise ValueError(
            f"Expected static_spatial [F,R,C], [B,F,R,C], or [B,T,F,R,C], got {tuple(static_spatial.shape)}"
        )
    return static_spatial.to(device=device, dtype=dtype)


def _forward_temporal_edge_type(lag: int) -> int:
    return TEMPORAL_EDGE_START + lag - 1


def _reverse_temporal_edge_type(lag: int, temporal_lags: int) -> int:
    return TEMPORAL_EDGE_START + temporal_lags + lag - 1


def _target_lag_features(demand: torch.Tensor, feature_count: int) -> torch.Tensor:
    """Return explicit target-cell lag features for residual forecasting.

    Columns are ordered by direct usefulness and interpretability:
    last demand, previous demand, first difference, and historical mean.
    """

    timesteps, rows, cols = demand.shape
    cells = rows * cols
    last = demand[-1].reshape(cells, 1)
    prev = demand[-2].reshape(cells, 1) if timesteps >= 2 else last
    feature_columns = [
        last,
        prev,
        last - prev,
        demand.mean(dim=0).reshape(cells, 1),
    ]
    if feature_count <= len(feature_columns):
        return torch.cat(feature_columns[:feature_count], dim=1)

    extras = []
    for lag in range(3, feature_count - len(feature_columns) + 3):
        index = max(timesteps - lag, 0)
        extras.append(demand[index].reshape(cells, 1))
    return torch.cat(feature_columns + extras, dim=1)


def _inverse_normalize_lag_demand(
    demand: torch.Tensor,
    mean: float | torch.Tensor | None,
    std: float | torch.Tensor | None,
) -> torch.Tensor:
    if mean is None or std is None:
        return demand
    mean_tensor = torch.as_tensor(mean, device=demand.device, dtype=demand.dtype)
    std_tensor = torch.as_tensor(std, device=demand.device, dtype=demand.dtype)
    return demand * std_tensor + mean_tensor


def _grid_spatial_edges(rows: int, cols: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    sources = []
    targets = []
    for r in range(rows):
        for c in range(cols):
            node = r * cols + c
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    sources.append(nr * cols + nc)
                    targets.append(node)
    return (
        torch.tensor(sources, device=device, dtype=torch.long),
        torch.tensor(targets, device=device, dtype=torch.long),
    )
