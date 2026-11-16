from __future__ import annotations

import numpy as np
import pytest
import torch


def _write_od_graph(path, *, sorted_edges: bool = True) -> None:
    edge_bin_idx = np.asarray([0, 0, 1, 2, 2, 3, 5], dtype=np.int32)
    edge_src = np.asarray([0, 1, 0, 1, 2, 0, 2], dtype=np.int32)
    edge_dst = np.asarray([1, 2, 2, 0, 1, 2, 0], dtype=np.int32)
    edge_count = np.asarray([2, 1, 3, 1, 4, 2, 1], dtype=np.uint32)
    if not sorted_edges:
        order = np.asarray([3, 0, 6, 2, 5, 1, 4])
        edge_bin_idx = edge_bin_idx[order]
        edge_src = edge_src[order]
        edge_dst = edge_dst[order]
        edge_count = edge_count[order]
    np.savez(
        path,
        city=np.asarray("ToyOD"),
        grid_cell_size=np.asarray(1000, dtype=np.int32),
        time_bin_size=np.asarray(1.0, dtype=np.float32),
        rows=np.asarray(1, dtype=np.int32),
        cols=np.asarray(3, dtype=np.int32),
        node_rows=np.asarray([0, 0, 0], dtype=np.int16),
        node_cols=np.asarray([0, 1, 2], dtype=np.int16),
        pickup_counts=np.asarray(
            [
                [2, 0, 1],
                [1, 3, 0],
                [0, 1, 4],
                [2, 2, 1],
                [3, 0, 2],
                [1, 4, 2],
            ],
            dtype=np.float32,
        ),
        dropoff_counts=np.asarray(
            [
                [0, 2, 1],
                [2, 2, 0],
                [1, 0, 3],
                [1, 2, 2],
                [0, 3, 1],
                [2, 1, 3],
            ],
            dtype=np.float32,
        ),
        local_trip_counts=np.asarray(
            [
                [0, 0, 1],
                [1, 0, 0],
                [0, 1, 0],
                [0, 0, 1],
                [1, 0, 0],
                [0, 1, 1],
            ],
            dtype=np.float32,
        ),
        additional_time_features=np.arange(48, dtype=np.float32).reshape(6, 8),
        edge_bin_idx=edge_bin_idx,
        edge_src=edge_src,
        edge_dst=edge_dst,
        edge_count=edge_count,
        edge_mean_distance_m=np.linspace(500, 1500, 7, dtype=np.float32),
        edge_mean_duration_s=np.linspace(300, 900, 7, dtype=np.float32),
    )


def _assert_graphs_equal(reference, cached) -> None:
    for field in reference.__dataclass_fields__:
        expected = getattr(reference, field)
        actual = getattr(cached, field)
        if torch.is_tensor(expected):
            assert torch.equal(expected, actual), field
        else:
            assert expected == actual, field


@pytest.mark.parametrize("sorted_edges", [True, False])
@pytest.mark.parametrize("transform", ["linear", "log1p"])
def test_od_store_runtime_cache_is_bitwise_equivalent(
    tmp_path,
    sorted_edges: bool,
    transform: str,
) -> None:
    from routenam.data.od_graph import (
        TemporalODGraphStore,
        _build_od_spatiotemporal_graph_from_data,
    )

    graph_path = tmp_path / "toy_odgraph.npz"
    _write_od_graph(graph_path, sorted_edges=sorted_edges)
    store = TemporalODGraphStore(graph_path)
    kwargs = {
        "start_bin": 1,
        "timesteps": 3,
        "target_lag_feature_count": 2,
        "include_od_edges": True,
        "temporal_lags": 2,
        "include_temporal_reverse_edges": True,
        "edge_weight_transform": transform,
        "node_count_transform": transform,
        "include_od_node_features": True,
        "od_node_feature_transform": transform,
        "include_node_context_features": True,
        "node_context_feature_transform": transform,
        "include_graph_level_features": True,
        "graph_level_feature_transform": transform,
        "device": "cpu",
    }

    cached = store.build_window(**kwargs)
    reference = _build_od_spatiotemporal_graph_from_data(store.data, **kwargs)

    _assert_graphs_equal(reference, cached)
    assert (("edge_bin_offsets",) in store._tensor_cache) is sorted_edges


def test_od_store_returned_slices_cannot_poison_runtime_cache(tmp_path) -> None:
    from routenam.data.od_graph import TemporalODGraphStore

    graph_path = tmp_path / "toy_odgraph.npz"
    _write_od_graph(graph_path)
    store = TemporalODGraphStore(graph_path)
    kwargs = {
        "start_bin": 1,
        "timesteps": 3,
        "target_lag_feature_count": 2,
        "include_graph_level_features": True,
        "device": "cpu",
    }
    graph = store.build_window(**kwargs)
    expected_target = graph.target.clone()
    expected_persistence = graph.persistence_lag.clone()
    expected_graph_features = graph.graph_features.clone()

    graph.target.add_(1000)
    graph.persistence_lag.add_(1000)
    graph.graph_features.add_(1000)
    rebuilt = store.build_window(**kwargs)

    assert torch.equal(rebuilt.target, expected_target)
    assert torch.equal(rebuilt.persistence_lag, expected_persistence)
    assert torch.equal(rebuilt.graph_features, expected_graph_features)
