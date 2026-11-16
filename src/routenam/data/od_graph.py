from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Iterable

import numpy as np
import pandas as pd
from pyproj import Transformer

from routenam.graph_data import SpatioTemporalGraphBatch

if TYPE_CHECKING:
    import torch


ADDITIONAL_TIME_FEATURE_NAMES = (
    "weekday",
    "hour",
    "month",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "weekday_sin",
    "weekday_cos",
)

OD_NODE_FEATURE_NAMES = (
    "out_flow",
    "in_flow",
    "out_degree",
    "in_degree",
    "self_flow",
    "out_mean_distance_km",
    "in_mean_distance_km",
    "out_mean_duration_h",
    "in_mean_duration_h",
)

OD_NODE_CONTEXT_FEATURE_NAMES = (
    "node_total_pickup_flow",
    "node_total_dropoff_flow",
    "node_total_local_flow",
    "node_total_out_flow",
    "node_total_in_flow",
    "node_out_degree",
    "node_in_degree",
    "node_self_flow_share",
    "node_pickup_share",
    "node_dropoff_share",
    "node_flow_balance",
    "node_mean_out_distance_km",
    "node_mean_in_distance_km",
    "node_mean_out_duration_h",
    "node_mean_in_duration_h",
)

BASE_GRAPH_LEVEL_FEATURE_NAMES = (
    "citywide_pickup_flow",
    "citywide_dropoff_flow",
    "citywide_local_flow",
    "active_pickup_nodes",
    "active_dropoff_nodes",
    "active_od_edges",
    "od_trip_flow",
    "self_loop_flow",
    "self_loop_share",
    "mean_edge_distance_km",
    "mean_edge_duration_h",
)


@dataclass(frozen=True)
class ODGraphSummary:
    city: str
    grid_cell_size: int
    time_bin_size: float
    rows: int
    cols: int
    grid_cells_rect: int
    active_nodes: int
    bins: int
    trips_after_initial_filter: int
    trips_after_grid_filter: int
    near_trip_count: int
    near_trip_share: float
    unique_od_pairs_overall: int
    temporal_edge_rows: int
    nonzero_edge_bins: int
    avg_edges_per_nonzero_bin: float
    p95_edges_per_nonzero_bin: float
    max_edges_per_bin: int
    grid_sample_nodes_t4: int
    grid_sample_edges_t4_lag1: int
    od_sample_nodes_t4: int
    od_est_sample_edges_t4_lag1: float
    output_path: str

    def as_dict(self) -> dict[str, object]:
        return self.__dict__.copy()


class TemporalODGraphStore:
    """In-memory OD graph artifact with cheap window materialization."""

    def __init__(self, graph_path: Path | str):
        self.graph_path = Path(graph_path)
        loaded = np.load(self.graph_path)
        self.data = {name: loaded[name] for name in loaded.files}
        self._tensor_cache: dict[tuple[object, ...], object] = {}
        edge_bins = np.asarray(self.data["edge_bin_idx"])
        if edge_bins.size <= 1 or bool(np.all(edge_bins[1:] >= edge_bins[:-1])):
            bin_ids = np.arange(self.bins + 1, dtype=edge_bins.dtype)
            self._tensor_cache[("edge_bin_offsets",)] = np.searchsorted(edge_bins, bin_ids)

    @property
    def bins(self) -> int:
        return int(self.data["pickup_counts"].shape[0])

    @property
    def node_count(self) -> int:
        return int(self.data["pickup_counts"].shape[1])

    @property
    def city(self) -> str:
        return str(self.data["city"])

    @property
    def grid_cell_size(self) -> int:
        return int(self.data["grid_cell_size"])

    @property
    def time_bin_size(self) -> float:
        return float(self.data["time_bin_size"])

    def build_window(self, **kwargs) -> SpatioTemporalGraphBatch:
        if bool(kwargs.get("include_od_node_features", False)):
            transform = str(kwargs.get("od_node_feature_transform", "log1p"))
            key = _od_node_features_key(transform)
            if key not in self.data:
                self.data[key] = _precompute_od_node_features(self.data, transform=transform)
        if bool(kwargs.get("include_node_context_features", False)):
            transform = str(kwargs.get("node_context_feature_transform", "log1p"))
            key = _node_context_features_key(transform)
            if key not in self.data and not _data_has_key(self.data, "node_context_features"):
                self.data[key] = _precompute_od_node_context_features(self.data, transform=transform)
                self.data["node_context_feature_names"] = np.asarray(OD_NODE_CONTEXT_FEATURE_NAMES)
        if bool(kwargs.get("include_graph_level_features", False)):
            transform = str(kwargs.get("graph_level_feature_transform", "log1p"))
            key = _graph_level_features_key(transform)
            if key not in self.data and not _data_has_key(self.data, "graph_level_features"):
                self.data[key] = _precompute_base_graph_level_features(self.data, transform=transform)
                self.data["graph_level_feature_names"] = np.asarray(BASE_GRAPH_LEVEL_FEATURE_NAMES)
        return _build_od_spatiotemporal_graph_from_data(
            self.data,
            _tensor_cache=self._tensor_cache,
            **kwargs,
        )


def _build_od_spatiotemporal_graph_from_data(
    data,
    *,
    start_bin: int,
    timesteps: int = 4,
    predict_ahead: int = 0,
    target_lag_feature_count: int = 4,
    include_od_edges: bool = True,
    temporal_lags: int = 1,
    include_temporal_reverse_edges: bool = False,
    edge_weight_transform: str = "log1p",
    node_count_transform: str = "log1p",
    include_od_node_features: bool = False,
    od_node_feature_transform: str = "log1p",
    include_node_context_features: bool = False,
    node_context_feature_transform: str = "log1p",
    include_graph_level_features: bool = False,
    graph_level_feature_transform: str = "log1p",
    device: str | "torch.device" = "cpu",
    _tensor_cache: dict[tuple[object, ...], object] | None = None,
) -> SpatioTemporalGraphBatch:
    """Materialize one time-local OD graph window for ST-GraphBEAM.

    The graph uses compact active cells as nodes. For every input bin it adds
    self edges and, optionally, observed directed OD-flow edges. Temporal edges
    connect each node to itself in later input bins. The target is next-bin
    pickup demand.
    """

    import torch

    if edge_weight_transform not in {"log1p", "linear"}:
        raise ValueError("edge_weight_transform must be 'log1p' or 'linear'")
    if node_count_transform not in {"log1p", "linear"}:
        raise ValueError("node_count_transform must be 'log1p' or 'linear'")
    if od_node_feature_transform not in {"log1p", "linear"}:
        raise ValueError("od_node_feature_transform must be 'log1p' or 'linear'")
    if node_context_feature_transform not in {"log1p", "linear"}:
        raise ValueError("node_context_feature_transform must be 'log1p' or 'linear'")
    if graph_level_feature_transform not in {"log1p", "linear"}:
        raise ValueError("graph_level_feature_transform must be 'log1p' or 'linear'")

    resolved_device = torch.device(device)
    if resolved_device.type == "cuda" and resolved_device.index is None:
        resolved_device = torch.device("cuda", torch.cuda.current_device())
    device = resolved_device
    device_key = str(resolved_device)

    def cached_tensor(name: str, values) -> torch.Tensor:
        if _tensor_cache is None:
            return torch.as_tensor(values, dtype=torch.float32, device=device)
        key = (device_key, name)
        tensor = _tensor_cache.get(key)
        if tensor is None:
            tensor = torch.as_tensor(values, dtype=torch.float32, device=device)
            _tensor_cache[key] = tensor
        return tensor

    def cached_result(name: str, factory) -> torch.Tensor:
        if _tensor_cache is None:
            return factory()
        key = (device_key, name)
        tensor = _tensor_cache.get(key)
        if tensor is None:
            tensor = factory()
            _tensor_cache[key] = tensor
        return tensor

    pickup = cached_tensor("pickup_counts", data["pickup_counts"])
    dropoff = cached_tensor("dropoff_counts", data["dropoff_counts"])
    local = cached_tensor("local_trip_counts", data["local_trip_counts"])
    pickup_features = cached_result(
        f"pickup_features:{node_count_transform}",
        lambda: _count_features(pickup, node_count_transform),
    )
    dropoff_features = cached_result(
        f"dropoff_features:{node_count_transform}",
        lambda: _count_features(dropoff, node_count_transform),
    )
    local_features = cached_result(
        f"local_features:{node_count_transform}",
        lambda: _count_features(local, node_count_transform),
    )
    additional = cached_tensor("additional_time_features", data["additional_time_features"])
    node_rows = cached_tensor("node_rows", data["node_rows"])
    node_cols = cached_tensor("node_cols", data["node_cols"])
    rows = int(data["rows"])
    cols = int(data["cols"])
    node_count = int(pickup.size(1))
    n_bins = int(pickup.size(0))
    od_node_features = None
    if include_od_node_features:
        od_feature_key = _od_node_features_key(od_node_feature_transform)
        if _data_has_key(data, od_feature_key):
            od_feature_values = data[od_feature_key]
        else:
            od_feature_values = _precompute_od_node_features(data, transform=od_node_feature_transform)
        od_node_features = cached_tensor(
            f"od_node_features:{od_node_feature_transform}",
            od_feature_values,
        )
        if od_node_features.shape[:2] != (n_bins, node_count):
            raise ValueError(
                "OD node features must be [bins, nodes, features], got "
                f"{tuple(od_node_features.shape)} for {(n_bins, node_count)}"
            )
    node_context_features = None
    if include_node_context_features:
        if _data_has_key(data, "node_context_features"):
            node_context_values = data["node_context_features"]
        else:
            context_feature_key = _node_context_features_key(node_context_feature_transform)
            if _data_has_key(data, context_feature_key):
                node_context_values = data[context_feature_key]
            else:
                node_context_values = _precompute_od_node_context_features(
                    data,
                    transform=node_context_feature_transform,
                )
        node_context_features = cached_tensor(
            f"node_context_features:{node_context_feature_transform}",
            node_context_values,
        )
        if node_context_features.dim() != 2 or node_context_features.size(0) != node_count:
            raise ValueError(
                "Node-context features must be [nodes, features], got "
                f"{tuple(node_context_features.shape)} for nodes={node_count}"
            )
    graph_level_features = None
    if include_graph_level_features:
        if _data_has_key(data, "graph_level_features"):
            graph_feature_values = data["graph_level_features"]
        else:
            graph_feature_key = _graph_level_features_key(graph_level_feature_transform)
            if _data_has_key(data, graph_feature_key):
                graph_feature_values = data[graph_feature_key]
            else:
                graph_feature_values = _precompute_base_graph_level_features(
                    data,
                    transform=graph_level_feature_transform,
                )
        graph_feature_values = _append_static_graph_context_features(data, graph_feature_values)
        graph_level_features = cached_tensor(
            f"graph_level_features:{graph_level_feature_transform}",
            graph_feature_values,
        )
        if graph_level_features.dim() != 2 or graph_level_features.size(0) != n_bins:
            raise ValueError(
                "Graph-level features must be [bins, features], got "
                f"{tuple(graph_level_features.shape)} for bins={n_bins}"
            )
    start_bin = int(start_bin)
    timesteps = int(timesteps)
    target_bin = start_bin + timesteps + int(predict_ahead)
    if start_bin < 0 or start_bin + timesteps > n_bins or target_bin >= n_bins:
        raise IndexError(
            f"Invalid OD graph window start={start_bin}, timesteps={timesteps}, "
            f"predict_ahead={predict_ahead}, bins={n_bins}"
        )

    row_coord = (node_rows / max(rows - 1, 1)).view(node_count, 1)
    col_coord = (node_cols / max(cols - 1, 1)).view(node_count, 1)
    node_features = []
    batch = []
    cell_index = []
    time_index = []
    for local_t, global_t in enumerate(range(start_bin, start_bin + timesteps)):
        time_coord = torch.full((node_count, 1), local_t / max(timesteps - 1, 1), device=device)
        add = additional[global_t].view(1, -1).expand(node_count, -1)
        feature_parts = [
            pickup_features[global_t].view(node_count, 1),
            dropoff_features[global_t].view(node_count, 1),
            local_features[global_t].view(node_count, 1),
            row_coord,
            col_coord,
            time_coord,
            add,
        ]
        if od_node_features is not None:
            feature_parts.append(od_node_features[global_t])
        if node_context_features is not None:
            feature_parts.append(node_context_features)
        if graph_level_features is not None:
            feature_parts.append(graph_level_features[global_t].view(1, -1).expand(node_count, -1))
        node_features.append(
            torch.cat(
                feature_parts,
                dim=1,
            )
        )
        batch.append(torch.zeros(node_count, dtype=torch.long, device=device))
        cell_index.append(torch.arange(node_count, dtype=torch.long, device=device))
        time_index.append(torch.full((node_count,), local_t, dtype=torch.long, device=device))

    edge_sources = []
    edge_targets = []
    edge_types = []
    edge_weights = []
    edge_bin_idx = data["edge_bin_idx"]
    edge_src = data["edge_src"]
    edge_dst = data["edge_dst"]
    edge_count = data["edge_count"].astype(np.float32, copy=False)
    edge_offsets = (
        _tensor_cache.get(("edge_bin_offsets",))
        if _tensor_cache is not None
        else None
    )
    num_temporal_edge_types = temporal_lags * (2 if include_temporal_reverse_edges else 1)
    od_edge_type = 1
    temporal_edge_start = 2
    num_edge_types = temporal_edge_start + num_temporal_edge_types

    for local_t, global_t in enumerate(range(start_bin, start_bin + timesteps)):
        base = local_t * node_count
        local_nodes = base + torch.arange(node_count, dtype=torch.long, device=device)
        edge_sources.append(local_nodes)
        edge_targets.append(local_nodes)
        edge_types.append(torch.zeros(node_count, dtype=torch.long, device=device))
        edge_weights.append(torch.ones(node_count, dtype=torch.float32, device=device))

        if edge_offsets is not None:
            edge_selection = slice(
                int(edge_offsets[global_t]),
                int(edge_offsets[global_t + 1]),
            )
            has_od_edges = edge_selection.stop > edge_selection.start
        else:
            edge_selection = edge_bin_idx == global_t
            has_od_edges = bool(np.any(edge_selection))
        if include_od_edges and has_od_edges:
            src = torch.as_tensor(edge_src[edge_selection], dtype=torch.long, device=device) + base
            dst = torch.as_tensor(edge_dst[edge_selection], dtype=torch.long, device=device) + base
            weights = torch.as_tensor(edge_count[edge_selection], dtype=torch.float32, device=device)
            if edge_weight_transform == "log1p":
                weights = torch.log1p(weights)
            edge_sources.append(src)
            edge_targets.append(dst)
            edge_types.append(torch.full((src.numel(),), od_edge_type, dtype=torch.long, device=device))
            edge_weights.append(weights.clamp_min(1.0))

        for lag in range(1, int(temporal_lags) + 1):
            if local_t + lag >= timesteps:
                continue
            lagged_nodes = (local_t + lag) * node_count + torch.arange(node_count, dtype=torch.long, device=device)
            edge_sources.append(local_nodes)
            edge_targets.append(lagged_nodes)
            edge_types.append(
                torch.full((node_count,), temporal_edge_start + lag - 1, dtype=torch.long, device=device)
            )
            edge_weights.append(torch.ones(node_count, dtype=torch.float32, device=device))
            if include_temporal_reverse_edges:
                reverse_type = temporal_edge_start + int(temporal_lags) + lag - 1
                edge_sources.append(lagged_nodes)
                edge_targets.append(local_nodes)
                edge_types.append(torch.full((node_count,), reverse_type, dtype=torch.long, device=device))
                edge_weights.append(torch.ones(node_count, dtype=torch.float32, device=device))

    lag_history = pickup[start_bin : start_bin + timesteps]
    target_lag_features = _target_lag_features_from_counts(lag_history, int(target_lag_feature_count))
    target_node_index = (timesteps - 1) * node_count + torch.arange(node_count, dtype=torch.long, device=device)
    target = pickup[target_bin]
    persistence_lag = lag_history[-1]
    graph_features = (
        graph_level_features[start_bin : start_bin + timesteps]
        if graph_level_features is not None
        else None
    )
    if _tensor_cache is not None:
        target = target.clone()
        persistence_lag = persistence_lag.clone()
        if graph_features is not None:
            graph_features = graph_features.clone()

    return SpatioTemporalGraphBatch(
        node_features=torch.cat(node_features, dim=0),
        edge_index=torch.stack((torch.cat(edge_sources), torch.cat(edge_targets)), dim=0),
        edge_type=torch.cat(edge_types),
        edge_weight=torch.cat(edge_weights),
        target_node_index=target_node_index,
        num_edge_types=num_edge_types,
        batch=torch.cat(batch),
        target=target,
        cell_index=torch.cat(cell_index),
        time_index=torch.cat(time_index),
        target_lag_features=target_lag_features,
        persistence_lag=persistence_lag,
        graph_features=graph_features,
    )


def additional_time_features(bin_start_times: pd.DatetimeIndex) -> np.ndarray:
    weekday = bin_start_times.weekday.to_numpy(dtype=np.float32)
    hour = bin_start_times.hour.to_numpy(dtype=np.float32) + bin_start_times.minute.to_numpy(dtype=np.float32) / 60.0
    month = bin_start_times.month.to_numpy(dtype=np.float32)
    is_weekend = (weekday >= 5).astype(np.float32)
    hour_angle = 2.0 * np.pi * hour / 24.0
    weekday_angle = 2.0 * np.pi * weekday / 7.0
    return np.column_stack(
        [
            weekday,
            hour,
            month,
            is_weekend,
            np.sin(hour_angle),
            np.cos(hour_angle),
            np.sin(weekday_angle),
            np.cos(weekday_angle),
        ]
    ).astype(np.float32)


def _target_lag_features_from_counts(history, feature_count: int):
    import torch

    if feature_count <= 0:
        return None
    last = history[-1].reshape(-1, 1)
    prev = history[-2].reshape(-1, 1) if history.size(0) >= 2 else last
    columns = [last, prev, last - prev, history.mean(dim=0).reshape(-1, 1)]
    if feature_count <= len(columns):
        return torch.cat(columns[:feature_count], dim=1)
    extras = []
    for lag in range(3, feature_count - len(columns) + 3):
        index = max(history.size(0) - lag, 0)
        extras.append(history[index].reshape(-1, 1))
    return torch.cat(columns + extras, dim=1)


def _count_features(values, transform: str):
    import torch

    if transform == "linear":
        return values
    return torch.log1p(values.clamp_min(0.0))


def _od_node_features_key(transform: str) -> str:
    return f"_od_node_features_{transform}"


def _graph_level_features_key(transform: str) -> str:
    return f"_graph_level_features_{transform}"


def _node_context_features_key(transform: str) -> str:
    return f"_node_context_features_{transform}"


def _data_has_key(data, key: str) -> bool:
    files = getattr(data, "files", None)
    if files is not None:
        return key in files
    return key in data


def _np_safe_divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    result = np.zeros_like(numerator, dtype=np.float32)
    mask = denominator > 0
    result[mask] = numerator[mask] / denominator[mask]
    return result


def _count_like_od_feature(values: np.ndarray, transform: str) -> np.ndarray:
    values = values.astype(np.float32, copy=False)
    if transform == "linear":
        return values
    return np.log1p(np.clip(values, a_min=0.0, a_max=None)).astype(np.float32)


def _precompute_od_node_features(data, *, transform: str) -> np.ndarray:
    """Aggregate sparse OD edges into node-time features for GraphBEAM inputs."""

    if transform not in {"log1p", "linear"}:
        raise ValueError("transform must be 'log1p' or 'linear'")
    pickup_counts = np.asarray(data["pickup_counts"])
    bins = int(pickup_counts.shape[0])
    node_count = int(pickup_counts.shape[1])
    size = bins * node_count
    edge_bin = np.asarray(data["edge_bin_idx"], dtype=np.int64)
    edge_src = np.asarray(data["edge_src"], dtype=np.int64)
    edge_dst = np.asarray(data["edge_dst"], dtype=np.int64)
    edge_count = np.asarray(data["edge_count"], dtype=np.float32)
    edge_distance = np.asarray(data["edge_mean_distance_m"], dtype=np.float32)
    edge_duration = np.asarray(data["edge_mean_duration_s"], dtype=np.float32)

    src_keys = edge_bin * node_count + edge_src
    dst_keys = edge_bin * node_count + edge_dst
    out_flow = np.bincount(src_keys, weights=edge_count, minlength=size).reshape(bins, node_count).astype(np.float32)
    in_flow = np.bincount(dst_keys, weights=edge_count, minlength=size).reshape(bins, node_count).astype(np.float32)
    out_degree = np.bincount(src_keys, minlength=size).reshape(bins, node_count).astype(np.float32)
    in_degree = np.bincount(dst_keys, minlength=size).reshape(bins, node_count).astype(np.float32)
    out_distance_sum = np.bincount(
        src_keys,
        weights=edge_count * edge_distance,
        minlength=size,
    ).reshape(bins, node_count).astype(np.float32)
    in_distance_sum = np.bincount(
        dst_keys,
        weights=edge_count * edge_distance,
        minlength=size,
    ).reshape(bins, node_count).astype(np.float32)
    out_duration_sum = np.bincount(
        src_keys,
        weights=edge_count * edge_duration,
        minlength=size,
    ).reshape(bins, node_count).astype(np.float32)
    in_duration_sum = np.bincount(
        dst_keys,
        weights=edge_count * edge_duration,
        minlength=size,
    ).reshape(bins, node_count).astype(np.float32)
    self_mask = edge_src == edge_dst
    self_flow = np.bincount(
        src_keys[self_mask],
        weights=edge_count[self_mask],
        minlength=size,
    ).reshape(bins, node_count).astype(np.float32)

    features = np.stack(
        [
            _count_like_od_feature(out_flow, transform),
            _count_like_od_feature(in_flow, transform),
            _count_like_od_feature(out_degree, transform),
            _count_like_od_feature(in_degree, transform),
            _count_like_od_feature(self_flow, transform),
            _np_safe_divide(out_distance_sum, out_flow) / 1000.0,
            _np_safe_divide(in_distance_sum, in_flow) / 1000.0,
            _np_safe_divide(out_duration_sum, out_flow) / 3600.0,
            _np_safe_divide(in_duration_sum, in_flow) / 3600.0,
        ],
        axis=-1,
    )
    return features.astype(np.float32, copy=False)


def _precompute_od_node_context_features(data, *, transform: str) -> np.ndarray:
    """Return static node covariates aggregated over the whole OD artifact."""

    if transform not in {"log1p", "linear"}:
        raise ValueError("transform must be 'log1p' or 'linear'")
    pickup = np.asarray(data["pickup_counts"], dtype=np.float32)
    dropoff = np.asarray(data["dropoff_counts"], dtype=np.float32)
    local = np.asarray(data["local_trip_counts"], dtype=np.float32)
    node_count = int(pickup.shape[1])
    edge_src = np.asarray(data["edge_src"], dtype=np.int64)
    edge_dst = np.asarray(data["edge_dst"], dtype=np.int64)
    edge_count = np.asarray(data["edge_count"], dtype=np.float32)
    edge_distance = np.asarray(data["edge_mean_distance_m"], dtype=np.float32)
    edge_duration = np.asarray(data["edge_mean_duration_s"], dtype=np.float32)

    total_pickup = pickup.sum(axis=0).astype(np.float32)
    total_dropoff = dropoff.sum(axis=0).astype(np.float32)
    total_local = local.sum(axis=0).astype(np.float32)
    total_out = np.bincount(edge_src, weights=edge_count, minlength=node_count).astype(np.float32)
    total_in = np.bincount(edge_dst, weights=edge_count, minlength=node_count).astype(np.float32)
    out_degree = np.bincount(edge_src, minlength=node_count).astype(np.float32)
    in_degree = np.bincount(edge_dst, minlength=node_count).astype(np.float32)
    self_mask = edge_src == edge_dst
    self_flow = np.bincount(edge_src[self_mask], weights=edge_count[self_mask], minlength=node_count).astype(np.float32)
    out_distance_sum = np.bincount(
        edge_src,
        weights=edge_count * edge_distance,
        minlength=node_count,
    ).astype(np.float32)
    in_distance_sum = np.bincount(
        edge_dst,
        weights=edge_count * edge_distance,
        minlength=node_count,
    ).astype(np.float32)
    out_duration_sum = np.bincount(
        edge_src,
        weights=edge_count * edge_duration,
        minlength=node_count,
    ).astype(np.float32)
    in_duration_sum = np.bincount(
        edge_dst,
        weights=edge_count * edge_duration,
        minlength=node_count,
    ).astype(np.float32)

    total_pickup_sum = np.asarray(total_pickup.sum(), dtype=np.float32)
    total_dropoff_sum = np.asarray(total_dropoff.sum(), dtype=np.float32)
    total_flow = total_pickup + total_dropoff
    features = np.column_stack(
        [
            _count_like_od_feature(total_pickup, transform),
            _count_like_od_feature(total_dropoff, transform),
            _count_like_od_feature(total_local, transform),
            _count_like_od_feature(total_out, transform),
            _count_like_od_feature(total_in, transform),
            _count_like_od_feature(out_degree, transform),
            _count_like_od_feature(in_degree, transform),
            _np_safe_divide(self_flow, total_out),
            _np_safe_divide(total_pickup, np.full(node_count, total_pickup_sum, dtype=np.float32)),
            _np_safe_divide(total_dropoff, np.full(node_count, total_dropoff_sum, dtype=np.float32)),
            _np_safe_divide(total_pickup - total_dropoff, total_flow),
            _np_safe_divide(out_distance_sum, total_out) / 1000.0,
            _np_safe_divide(in_distance_sum, total_in) / 1000.0,
            _np_safe_divide(out_duration_sum, total_out) / 3600.0,
            _np_safe_divide(in_duration_sum, total_in) / 3600.0,
        ]
    )
    return features.astype(np.float32, copy=False)


def _transform_graph_count_feature(values: np.ndarray, transform: str) -> np.ndarray:
    values = values.astype(np.float32, copy=False)
    if transform == "linear":
        return values
    return np.log1p(np.clip(values, a_min=0.0, a_max=None)).astype(np.float32)


def _precompute_base_graph_level_features(data, *, transform: str) -> np.ndarray:
    """Return per-bin graph-level covariates from the OD artifact itself."""

    if transform not in {"log1p", "linear"}:
        raise ValueError("transform must be 'log1p' or 'linear'")
    pickup = np.asarray(data["pickup_counts"], dtype=np.float32)
    dropoff = np.asarray(data["dropoff_counts"], dtype=np.float32)
    local = np.asarray(data["local_trip_counts"], dtype=np.float32)
    bins = int(pickup.shape[0])
    edge_bin = np.asarray(data["edge_bin_idx"], dtype=np.int64)
    edge_src = np.asarray(data["edge_src"], dtype=np.int64)
    edge_dst = np.asarray(data["edge_dst"], dtype=np.int64)
    edge_count = np.asarray(data["edge_count"], dtype=np.float32)
    edge_distance = np.asarray(data["edge_mean_distance_m"], dtype=np.float32)
    edge_duration = np.asarray(data["edge_mean_duration_s"], dtype=np.float32)

    citywide_pickup = pickup.sum(axis=1)
    citywide_dropoff = dropoff.sum(axis=1)
    citywide_local = local.sum(axis=1)
    active_pickup_nodes = (pickup > 0).sum(axis=1).astype(np.float32)
    active_dropoff_nodes = (dropoff > 0).sum(axis=1).astype(np.float32)
    active_od_edges = np.bincount(edge_bin, minlength=bins).astype(np.float32)
    od_trip_flow = np.bincount(edge_bin, weights=edge_count, minlength=bins).astype(np.float32)
    self_mask = edge_src == edge_dst
    self_loop_flow = np.bincount(edge_bin[self_mask], weights=edge_count[self_mask], minlength=bins).astype(np.float32)
    self_loop_share = _np_safe_divide(self_loop_flow, od_trip_flow)
    distance_sum = np.bincount(edge_bin, weights=edge_count * edge_distance, minlength=bins).astype(np.float32)
    duration_sum = np.bincount(edge_bin, weights=edge_count * edge_duration, minlength=bins).astype(np.float32)
    mean_distance_km = _np_safe_divide(distance_sum, od_trip_flow) / 1000.0
    mean_duration_h = _np_safe_divide(duration_sum, od_trip_flow) / 3600.0

    return np.column_stack(
        [
            _transform_graph_count_feature(citywide_pickup, transform),
            _transform_graph_count_feature(citywide_dropoff, transform),
            _transform_graph_count_feature(citywide_local, transform),
            _transform_graph_count_feature(active_pickup_nodes, transform),
            _transform_graph_count_feature(active_dropoff_nodes, transform),
            _transform_graph_count_feature(active_od_edges, transform),
            _transform_graph_count_feature(od_trip_flow, transform),
            _transform_graph_count_feature(self_loop_flow, transform),
            self_loop_share,
            mean_distance_km,
            mean_duration_h,
        ]
    ).astype(np.float32, copy=False)


def _append_static_graph_context_features(data, graph_feature_values: np.ndarray) -> np.ndarray:
    if not _data_has_key(data, "spatial_graph_context_features"):
        return graph_feature_values
    values = np.asarray(graph_feature_values, dtype=np.float32)
    static = np.asarray(data["spatial_graph_context_features"], dtype=np.float32).reshape(1, -1)
    if static.size == 0:
        return values
    if _data_has_key(data, "graph_level_feature_names") and _data_has_key(data, "spatial_graph_context_feature_names"):
        graph_names = {str(name) for name in np.asarray(data["graph_level_feature_names"])}
        static_names = {str(name) for name in np.asarray(data["spatial_graph_context_feature_names"])}
        if static_names and static_names.issubset(graph_names):
            return values
    repeated = np.broadcast_to(static, (values.shape[0], static.shape[1]))
    return np.concatenate([values, repeated], axis=1).astype(np.float32, copy=False)


def _straight_line_distance_m(chunk: pd.DataFrame, transformer: Transformer) -> np.ndarray:
    sx, sy = transformer.transform(chunk["start_lon"].to_numpy(np.float64), chunk["start_lat"].to_numpy(np.float64))
    ex, ey = transformer.transform(chunk["end_lon"].to_numpy(np.float64), chunk["end_lat"].to_numpy(np.float64))
    return np.hypot(np.asarray(sx) - np.asarray(ex), np.asarray(sy) - np.asarray(ey))


def _dense_counts(bin_idx: np.ndarray, node_idx: np.ndarray, n_bins: int, node_count: int) -> np.ndarray:
    if bin_idx.size == 0:
        return np.zeros((n_bins, node_count), dtype=np.float32)
    keys = bin_idx.astype(np.int64) * node_count + node_idx.astype(np.int64)
    counts = np.bincount(keys, minlength=n_bins * node_count)
    return counts.reshape(n_bins, node_count).astype(np.float32)


def _metric_edges(v_min: float, v_max: float, step: float) -> np.ndarray:
    count = max(1, int(math.ceil(((v_max - v_min) / step) - 1e-9)))
    return v_min + np.arange(count + 1, dtype=np.float64) * step
