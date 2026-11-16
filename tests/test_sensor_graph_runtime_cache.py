from __future__ import annotations

import numpy as np
import pytest
import torch


def _write_sensor_graph(path) -> None:
    values = np.asarray(
        [[10, 20], [11, 19], [12, 18], [13, 17], [14, 16], [15, 15]],
        dtype=np.float32,
    )
    np.savez(
        path,
        city=np.asarray("ToySensor"),
        time_bin_size=np.asarray(1.0, dtype=np.float32),
        values=values,
        observed_mask=np.ones_like(values, dtype=bool),
        additional_time_features=np.arange(48, dtype=np.float32).reshape(6, 8),
        node_lats=np.asarray([52.0, 52.1], dtype=np.float32),
        node_lons=np.asarray([13.0, 13.1], dtype=np.float32),
        edge_src=np.asarray([0, 1], dtype=np.int32),
        edge_dst=np.asarray([1, 0], dtype=np.int32),
        edge_weight=np.asarray([0.8, 0.8], dtype=np.float32),
        node_context_features=np.arange(6, dtype=np.float32).reshape(2, 3),
        node_temporal_features=np.arange(24, dtype=np.float32).reshape(6, 2, 2),
        graph_level_features=np.arange(18, dtype=np.float32).reshape(6, 3),
        value_mean=np.asarray(values.mean(), dtype=np.float32),
        value_std=np.asarray(values.std(), dtype=np.float32),
    )


def _assert_graphs_equal(reference, cached) -> None:
    for field in reference.__dataclass_fields__:
        expected = getattr(reference, field)
        actual = getattr(cached, field)
        if torch.is_tensor(expected):
            assert torch.equal(expected, actual), field
        else:
            assert expected == actual, field


@pytest.mark.parametrize("transform", ["linear", "log1p", "zscore"])
def test_sensor_store_runtime_cache_is_bitwise_equivalent(tmp_path, transform: str) -> None:
    from routenam.data.sensor_graph import (
        SensorGraphStore,
        build_sensor_spatiotemporal_graph,
    )

    graph_path = tmp_path / "toy_sensor_graph.npz"
    _write_sensor_graph(graph_path)
    store = SensorGraphStore(graph_path)
    kwargs = {
        "start_bin": 1,
        "timesteps": 3,
        "target_lag_feature_count": 2,
        "temporal_lags": 2,
        "include_temporal_reverse_edges": True,
        "value_feature_transform": transform,
        "include_node_context_features": True,
        "include_node_temporal_features": True,
        "include_graph_level_features": True,
        "device": "cpu",
    }

    cached = store.build_window(**kwargs)
    reference = build_sensor_spatiotemporal_graph(store.data, **kwargs)

    _assert_graphs_equal(reference, cached)


def test_sensor_store_returned_slices_cannot_poison_runtime_cache(tmp_path) -> None:
    from routenam.data.sensor_graph import SensorGraphStore

    graph_path = tmp_path / "toy_sensor_graph.npz"
    _write_sensor_graph(graph_path)
    store = SensorGraphStore(graph_path)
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
