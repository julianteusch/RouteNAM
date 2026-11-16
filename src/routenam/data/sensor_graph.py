from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from routenam.data.od_graph import additional_time_features
from routenam.graph_data import SpatioTemporalGraphBatch

if TYPE_CHECKING:
    import torch


SENSOR_GRAPH_LEVEL_FEATURE_NAMES = (
    "sensor_mean_value",
    "sensor_std_value",
    "sensor_min_value",
    "sensor_p10_value",
    "sensor_p90_value",
    "sensor_max_value",
    "sensor_active_share",
    "sensor_low_value_share",
    "sensor_high_value_share",
    "sensor_mean_abs_delta",
    "sensor_missing_share",
)

SENSOR_NODE_CONTEXT_FEATURE_NAMES = (
    "sensor_lat_norm",
    "sensor_lon_norm",
    "sensor_out_degree",
    "sensor_in_degree",
    "sensor_weighted_out_degree",
    "sensor_weighted_in_degree",
    "sensor_mean_out_distance_km",
    "sensor_mean_in_distance_km",
    "sensor_value_mean",
    "sensor_value_std",
    "sensor_value_p10",
    "sensor_value_p90",
    "sensor_missing_share",
)


class SensorGraphStore:
    """In-memory traffic-sensor graph artifact with window materialization."""

    def __init__(self, graph_path: Path | str):
        self.graph_path = Path(graph_path)
        loaded = np.load(self.graph_path, allow_pickle=True)
        self.data = {name: loaded[name] for name in loaded.files}
        self._tensor_cache: dict[tuple[object, ...], object] = {}

    @property
    def bins(self) -> int:
        return int(self.data["values"].shape[0])

    @property
    def node_count(self) -> int:
        return int(self.data["values"].shape[1])

    @property
    def city(self) -> str:
        return str(self.data["city"])

    @property
    def time_bin_size(self) -> float:
        return float(self.data["time_bin_size"])

    def build_window(self, **kwargs) -> SpatioTemporalGraphBatch:
        return build_sensor_spatiotemporal_graph(
            self.data,
            _tensor_cache=self._tensor_cache,
            **kwargs,
        )


def build_sensor_spatiotemporal_graph(
    data,
    *,
    start_bin: int,
    timesteps: int = 12,
    predict_ahead: int = 0,
    target_lag_feature_count: int = 4,
    temporal_lags: int = 1,
    include_temporal_reverse_edges: bool = False,
    value_feature_transform: str = "zscore",
    include_node_context_features: bool = True,
    include_node_temporal_features: bool = True,
    include_graph_level_features: bool = True,
    device: str | "torch.device" = "cpu",
    _tensor_cache: dict[tuple[object, ...], object] | None = None,
) -> SpatioTemporalGraphBatch:
    import torch

    if value_feature_transform not in {"zscore", "linear", "log1p"}:
        raise ValueError("value_feature_transform must be 'zscore', 'linear', or 'log1p'")
    resolved_device = torch.device(device)
    if resolved_device.type == "cuda" and resolved_device.index is None:
        resolved_device = torch.device("cuda", torch.cuda.current_device())
    device = resolved_device
    device_key = str(resolved_device)

    def cached_tensor(name: str, tensor_values, *, dtype=torch.float32):
        if _tensor_cache is None:
            return torch.as_tensor(tensor_values, dtype=dtype, device=device)
        key = (device_key, name, dtype)
        tensor = _tensor_cache.get(key)
        if tensor is None:
            tensor = torch.as_tensor(tensor_values, dtype=dtype, device=device)
            _tensor_cache[key] = tensor
        return tensor

    def cached_result(name: str, factory):
        if _tensor_cache is None:
            return factory()
        key = (device_key, name)
        value = _tensor_cache.get(key)
        if value is None:
            value = factory()
            _tensor_cache[key] = value
        return value

    values = cached_tensor("values", data["values"])
    observed_values = (
        data["observed_mask"]
        if "observed_mask" in _keys(data)
        else np.isfinite(data["values"])
    )
    observed = cached_tensor("observed_mask", observed_values)
    additional = cached_tensor("additional_time_features", data["additional_time_features"])
    node_count = int(values.size(1))
    n_bins = int(values.size(0))
    start_bin = int(start_bin)
    timesteps = int(timesteps)
    target_bin = start_bin + timesteps + int(predict_ahead)
    if start_bin < 0 or start_bin + timesteps > n_bins or target_bin >= n_bins:
        raise IndexError(
            f"Invalid sensor graph window start={start_bin}, timesteps={timesteps}, "
            f"predict_ahead={predict_ahead}, bins={n_bins}"
        )

    value_features = cached_result(
        f"value_features:{value_feature_transform}",
        lambda: _sensor_value_features(values, value_feature_transform, data),
    )
    node_lat = cached_tensor("node_lats", data["node_lats"])
    node_lon = cached_tensor("node_lons", data["node_lons"])
    lat_norm = cached_result(
        "node_lats_normalized",
        lambda: _normalize_1d(node_lat).view(node_count, 1),
    )
    lon_norm = cached_result(
        "node_lons_normalized",
        lambda: _normalize_1d(node_lon).view(node_count, 1),
    )
    node_context = None
    if include_node_context_features and "node_context_features" in _keys(data):
        node_context = cached_tensor("node_context_features", data["node_context_features"])
    node_temporal = None
    if include_node_temporal_features and "node_temporal_features" in _keys(data):
        node_temporal = cached_tensor("node_temporal_features", data["node_temporal_features"])
        if node_temporal.dim() != 3 or node_temporal.shape[:2] != (n_bins, node_count):
            raise ValueError(
                "node_temporal_features must be [bins, nodes, features], got "
                f"{tuple(node_temporal.shape)} for bins/nodes={(n_bins, node_count)}"
            )
    graph_level = None
    if include_graph_level_features and "graph_level_features" in _keys(data):
        graph_values = cached_result(
            "graph_level_values",
            lambda: _append_static_graph_context_features(
                data,
                data["graph_level_features"],
            ),
        )
        graph_level = cached_tensor("graph_level_features", graph_values)

    node_features = []
    batch = []
    cell_index = []
    time_index = []
    for local_t, global_t in enumerate(range(start_bin, start_bin + timesteps)):
        time_coord = torch.full((node_count, 1), local_t / max(timesteps - 1, 1), device=device)
        add = additional[global_t].view(1, -1).expand(node_count, -1)
        parts = [
            value_features[global_t].view(node_count, 1),
            observed[global_t].view(node_count, 1),
            lat_norm,
            lon_norm,
            time_coord,
            add,
        ]
        if node_context is not None:
            parts.append(node_context)
        if node_temporal is not None:
            parts.append(node_temporal[global_t])
        if graph_level is not None:
            parts.append(graph_level[global_t].view(1, -1).expand(node_count, -1))
        node_features.append(torch.cat(parts, dim=1))
        batch.append(torch.zeros(node_count, dtype=torch.long, device=device))
        cell_index.append(torch.arange(node_count, dtype=torch.long, device=device))
        time_index.append(torch.full((node_count,), local_t, dtype=torch.long, device=device))

    temporal_lags = max(1, min(int(temporal_lags), max(timesteps - 1, 1)))
    temporal_edge_types = temporal_lags * (2 if include_temporal_reverse_edges else 1)
    num_edge_types = 2 + temporal_edge_types
    edge_sources = []
    edge_targets = []
    edge_types = []
    edge_weights = []
    spatial_src = cached_tensor("edge_src", data["edge_src"], dtype=torch.long)
    spatial_dst = cached_tensor("edge_dst", data["edge_dst"], dtype=torch.long)
    spatial_weight = cached_tensor("edge_weight", data["edge_weight"])
    for local_t in range(timesteps):
        base = local_t * node_count
        local_nodes = base + torch.arange(node_count, dtype=torch.long, device=device)
        edge_sources.append(local_nodes)
        edge_targets.append(local_nodes)
        edge_types.append(torch.zeros(node_count, dtype=torch.long, device=device))
        edge_weights.append(torch.ones(node_count, dtype=torch.float32, device=device))

        edge_sources.append(base + spatial_src)
        edge_targets.append(base + spatial_dst)
        edge_types.append(torch.ones(spatial_src.numel(), dtype=torch.long, device=device))
        edge_weights.append(spatial_weight)

        for lag in range(1, temporal_lags + 1):
            if local_t + lag >= timesteps:
                continue
            future_nodes = (local_t + lag) * node_count + torch.arange(node_count, dtype=torch.long, device=device)
            edge_sources.append(local_nodes)
            edge_targets.append(future_nodes)
            edge_types.append(torch.full((node_count,), 2 + lag - 1, dtype=torch.long, device=device))
            edge_weights.append(torch.ones(node_count, dtype=torch.float32, device=device))
            if include_temporal_reverse_edges:
                reverse_type = 2 + temporal_lags + lag - 1
                edge_sources.append(future_nodes)
                edge_targets.append(local_nodes)
                edge_types.append(torch.full((node_count,), reverse_type, dtype=torch.long, device=device))
                edge_weights.append(torch.ones(node_count, dtype=torch.float32, device=device))

    history = values[start_bin : start_bin + timesteps]
    target_lag_features = _target_lag_features(history, int(target_lag_feature_count))
    target_node_index = (timesteps - 1) * node_count + torch.arange(node_count, dtype=torch.long, device=device)
    target = values[target_bin]
    persistence_lag = history[-1]
    graph_features = (
        graph_level[start_bin : start_bin + timesteps]
        if graph_level is not None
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


def compute_sensor_graph_level_features(values: np.ndarray, observed_mask: np.ndarray) -> np.ndarray:
    clean = np.where(observed_mask, values, np.nan).astype(np.float32, copy=False)
    empty_rows = np.asarray(observed_mask).sum(axis=1) == 0
    if empty_rows.any():
        clean = clean.copy()
        clean[empty_rows] = 0.0
    previous = np.vstack([clean[:1], clean[:-1]])
    abs_delta = np.abs(clean - previous)
    features = np.column_stack(
        [
            np.nanmean(clean, axis=1),
            np.nanstd(clean, axis=1),
            np.nanmin(clean, axis=1),
            np.nanpercentile(clean, 10, axis=1),
            np.nanpercentile(clean, 90, axis=1),
            np.nanmax(clean, axis=1),
            np.nanmean(observed_mask.astype(np.float32), axis=1),
            np.nanmean((clean < 25.0).astype(np.float32), axis=1),
            np.nanmean((clean > 60.0).astype(np.float32), axis=1),
            np.nanmean(abs_delta, axis=1),
            1.0 - np.nanmean(observed_mask.astype(np.float32), axis=1),
        ]
    )
    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def compute_sensor_node_context_features(
    *,
    values: np.ndarray,
    observed_mask: np.ndarray,
    node_lats: np.ndarray,
    node_lons: np.ndarray,
    edge_src: np.ndarray,
    edge_dst: np.ndarray,
    edge_weight: np.ndarray,
    edge_distance_m: np.ndarray,
) -> np.ndarray:
    node_count = int(values.shape[1])
    out_degree = np.bincount(edge_src, minlength=node_count).astype(np.float32)
    in_degree = np.bincount(edge_dst, minlength=node_count).astype(np.float32)
    weighted_out = np.bincount(edge_src, weights=edge_weight, minlength=node_count).astype(np.float32)
    weighted_in = np.bincount(edge_dst, weights=edge_weight, minlength=node_count).astype(np.float32)
    out_distance_sum = np.bincount(edge_src, weights=edge_distance_m, minlength=node_count).astype(np.float32)
    in_distance_sum = np.bincount(edge_dst, weights=edge_distance_m, minlength=node_count).astype(np.float32)
    clean = np.where(observed_mask, values, np.nan).astype(np.float32, copy=False)
    features = np.column_stack(
        [
            _normalize_np(node_lats),
            _normalize_np(node_lons),
            np.log1p(out_degree),
            np.log1p(in_degree),
            weighted_out,
            weighted_in,
            _safe_divide(out_distance_sum, out_degree) / 1000.0,
            _safe_divide(in_distance_sum, in_degree) / 1000.0,
            np.nanmean(clean, axis=0),
            np.nanstd(clean, axis=0),
            np.nanpercentile(clean, 10, axis=0),
            np.nanpercentile(clean, 90, axis=0),
            1.0 - np.nanmean(observed_mask.astype(np.float32), axis=0),
        ]
    )
    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def sensor_additional_time_features(bin_start_times: pd.DatetimeIndex) -> np.ndarray:
    return additional_time_features(bin_start_times)


def _sensor_value_features(values, transform: str, data):
    import torch

    if transform == "linear":
        return values
    if transform == "log1p":
        return torch.log1p(values.clamp_min(0.0))
    keys = _keys(data)
    mean = (
        float(data["value_mean"])
        if "value_mean" in keys
        else float(np.asarray(values.detach().cpu()).mean())
    )
    std = max(
        float(data["value_std"])
        if "value_std" in keys
        else float(np.asarray(values.detach().cpu()).std()),
        1e-6,
    )
    return (values - mean) / std


def _target_lag_features(history, feature_count: int):
    import torch

    feature_count = max(0, int(feature_count))
    if feature_count == 0:
        return None
    lags = []
    for lag in range(feature_count, 0, -1):
        index = max(history.size(0) - lag, 0)
        lags.append(history[index])
    return torch.stack(lags, dim=-1)


def _keys(data) -> set[str]:
    files = getattr(data, "files", None)
    return set(files if files is not None else data.keys())


def _append_static_graph_context_features(data, graph_feature_values: np.ndarray) -> np.ndarray:
    if "spatial_graph_context_features" not in _keys(data):
        return graph_feature_values
    values = np.asarray(graph_feature_values, dtype=np.float32)
    static = np.asarray(data["spatial_graph_context_features"], dtype=np.float32).reshape(1, -1)
    if static.size == 0:
        return values
    if "graph_level_feature_names" in _keys(data) and "spatial_graph_context_feature_names" in _keys(data):
        graph_names = {str(name) for name in np.asarray(data["graph_level_feature_names"])}
        static_names = {str(name) for name in np.asarray(data["spatial_graph_context_feature_names"])}
        if static_names and static_names.issubset(graph_names):
            return values
    repeated = np.broadcast_to(static, (values.shape[0], static.shape[1]))
    return np.concatenate([values, repeated], axis=1).astype(np.float32, copy=False)


def _normalize_1d(values):
    return (values - values.min()) / (values.max() - values.min()).clamp_min(1e-6)


def _normalize_np(values: np.ndarray) -> np.ndarray:
    values = values.astype(np.float32, copy=False)
    denom = float(values.max() - values.min())
    if denom <= 1e-6:
        return np.zeros_like(values, dtype=np.float32)
    return ((values - float(values.min())) / denom).astype(np.float32)


def _safe_divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    result = np.zeros_like(numerator, dtype=np.float32)
    mask = denominator > 0
    result[mask] = numerator[mask] / denominator[mask]
    return result
