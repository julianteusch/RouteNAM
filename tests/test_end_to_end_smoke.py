"""End-to-end smoke test without external data.

Builds a small synthetic OD graph artifact, trains RouteNAM for two epochs on CPU with
the release training script, and computes a local report from the saved checkpoint.
"""
from __future__ import annotations

import csv
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]


def _write_toy_od_graph(path: Path, *, bins: int = 96, nodes: int = 5, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    hours = np.arange(bins)
    rate = 2.0 + 1.5 * np.sin(2 * np.pi * hours / 24.0)[:, None] + rng.uniform(0.0, 1.0, size=(1, nodes))
    pickups = rng.poisson(np.clip(rate, 0.1, None)).astype(np.float32)
    dropoffs = rng.poisson(np.clip(rate[:, ::-1], 0.1, None)).astype(np.float32)
    local = rng.poisson(0.3, size=(bins, nodes)).astype(np.float32)
    edges = [(t, s, d, int(rng.integers(1, 4))) for t in range(bins) for s in range(nodes) for d in range(nodes)
             if s != d and rng.random() < 0.3]
    edge_bin, edge_src, edge_dst, edge_count = (np.asarray(col) for col in zip(*edges))
    start = pd.Timestamp("2024-01-01")
    times = pd.date_range(start, periods=bins, freq="h")
    calendar = np.stack([np.sin(2 * np.pi * times.hour / 24), np.cos(2 * np.pi * times.hour / 24),
                         np.sin(2 * np.pi * times.dayofweek / 7), np.cos(2 * np.pi * times.dayofweek / 7)], axis=1)
    np.savez(
        path,
        city=np.asarray("ToyOD"),
        grid_cell_size=np.asarray(1000, dtype=np.int32),
        time_bin_size=np.asarray(1.0, dtype=np.float32),
        rows=np.asarray(1, dtype=np.int32),
        cols=np.asarray(nodes, dtype=np.int32),
        node_rows=np.zeros(nodes, dtype=np.int16),
        node_cols=np.arange(nodes, dtype=np.int16),
        pickup_counts=pickups,
        dropoff_counts=dropoffs,
        local_trip_counts=local,
        additional_time_features=calendar.astype(np.float32),
        bin_start_times=times.values.astype("datetime64[ns]"),
        edge_bin_idx=edge_bin.astype(np.int32),
        edge_src=edge_src.astype(np.int32),
        edge_dst=edge_dst.astype(np.int32),
        edge_count=edge_count.astype(np.uint32),
        edge_mean_distance_m=rng.uniform(300, 2000, size=edge_bin.size).astype(np.float32),
        edge_mean_duration_s=rng.uniform(120, 1200, size=edge_bin.size).astype(np.float32),
    )


def _run(args: list[str]) -> None:
    result = subprocess.run([sys.executable, *args], cwd=REPO, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]


def test_train_and_local_report_on_toy_od_graph(tmp_path: Path) -> None:
    graph = tmp_path / "ToyOD_gcs_1000_tbs_1_odgraph.npz"
    _write_toy_od_graph(graph)
    results_csv = tmp_path / "result.csv"
    checkpoint = tmp_path / "checkpoint.pt"
    _run([
        "scripts/train_od_graphbeam.py", "--graph_path", str(graph), "--device", "cpu",
        "--epochs", "2", "--patience", "2", "--model_variant", "bn", "--distribution", "zinb",
        "--timesteps", "4", "--temporal_lags", "3", "--target_lag_feature_count", "4", "--lag_residual_features", "4",
        "--hidden_channels", "8", "--gnn_layers", "1", "--num_concepts", "2", "--effect_hidden_channels", "4",
        "--lag_residual_hidden_channels", "4", "--posterior_predictive_samples", "2", "--max_eval_windows", "4",
        "--results_csv", str(results_csv), "--checkpoint_path", str(checkpoint),
    ])
    row = next(csv.DictReader(results_csv.open()))
    for key in ("nll", "crps", "conditional_nll", "mae", "r2"):
        assert math.isfinite(float(row[key])), key
    assert checkpoint.exists()

    report_dir = tmp_path / "report"
    _run([
        "scripts/generate_od_graphbeam_case_study.py", "--checkpoint", str(checkpoint), "--device", "cpu",
        "--posterior_predictive_samples", "4", "--max_candidate_windows", "4",
        "--figure", str(report_dir / "local_report.pdf"), "--panel_dir", str(report_dir),
        "--summary_csv", str(report_dir / "summary.csv"),
    ])
    assert (report_dir / "summary.csv").exists()
