#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import Normalize, PowerNorm  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from routenam.data import TemporalODGraphStore  # noqa: E402
from routenam.models.st_graphbeam import STGraphBEAM  # noqa: E402
from routenam.models.st_graphbeam_bn import STGraphBEAMBN  # noqa: E402


TEXT_COLOR = "#242424"
MUTED_TEXT = "#565656"
GRID_COLOR = "#D9DEE7"
MISSING_COLOR = "#F3F3F1"
POSITIVE_COLOR = "#0072B2"
NEGATIVE_COLOR = "#D55E00"
TEMPORAL_COLOR = "#009E73"
SELF_COLOR = "#E69F00"
NEUTRAL_COLOR = "#8A8F98"


def set_academic_style(*, base_font_size: float = 7.0) -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
            "font.size": base_font_size,
            "axes.titlesize": base_font_size + 0.8,
            "axes.labelsize": base_font_size - 0.6,
            "xtick.labelsize": base_font_size - 1.0,
            "ytick.labelsize": base_font_size - 1.0,
            "legend.fontsize": base_font_size - 1.2,
            "axes.linewidth": 0.55,
            "axes.edgecolor": "#343434",
            "axes.labelcolor": TEXT_COLOR,
            "xtick.color": TEXT_COLOR,
            "ytick.color": TEXT_COLOR,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 180,
            "savefig.dpi": 360,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "legend.frameon": False,
        }
    )


def positive_power_norm(values: np.ndarray) -> Normalize:
    valid = np.asarray(values, dtype=np.float32)
    valid = valid[np.isfinite(valid)]
    valid = valid[valid >= 0.0]
    if valid.size == 0:
        return Normalize(vmin=0.0, vmax=1.0)
    vmax = float(valid.max())
    if not np.isfinite(vmax) or vmax <= 0.0:
        vmax = 1.0
    return PowerNorm(gamma=0.55, vmin=0.0, vmax=vmax)


def add_panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.08,
        1.04,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.2,
        fontweight="bold",
        color=TEXT_COLOR,
    )


def style_map_axis(ax: plt.Axes) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.45)
        spine.set_color("#C9CDD3")


def style_numeric_axis(ax: plt.Axes, *, axis: str = "both") -> None:
    ax.grid(axis=axis, color=GRID_COLOR, alpha=0.55, linewidth=0.35)
    ax.tick_params(axis="both", length=2.0, width=0.45, pad=1.5)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate one real-data OD-ST-GraphBEAM explanation case.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Checkpoint written by train_od_graphbeam.py.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--posterior_predictive_samples", type=int, default=64)
    parser.add_argument("--posterior_predictive_seed", type=int, default=13)
    parser.add_argument("--max_candidate_windows", type=int, default=96)
    parser.add_argument("--start_bin", type=int, default=None, help="Optional fixed case start bin.")
    parser.add_argument("--target_node", type=int, default=None, help="Optional fixed target node.")
    parser.add_argument("--case_label", default="", help="Optional label used in the summary CSV.")
    parser.add_argument(
        "--figure",
        type=Path,
        default=PROJECT_ROOT / "results" / "local_report" / "local_report.pdf",
    )
    parser.add_argument(
        "--panel_dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "local_report",
        help="Directory for individual panel PDFs used by LaTeX subfigures.",
    )
    parser.add_argument("--panel_prefix", default="local_report", help="Prefix for individual panel PDFs.")
    parser.add_argument(
        "--summary_csv",
        type=Path,
        default=PROJECT_ROOT / "results" / "local_report" / "summary.csv",
    )
    return parser.parse_args()


def load_checkpoint(path: Path) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def split_test_windows(store: TemporalODGraphStore, params: dict) -> np.ndarray:
    timesteps = int(params.get("timesteps", 4))
    predict_ahead = int(params.get("predict_ahead", 0))
    n_windows = store.bins - timesteps - predict_ahead
    if n_windows < 10:
        raise ValueError(f"Too few OD windows: {n_windows}")
    indices = np.arange(n_windows, dtype=np.int32)
    train_end = max(
        1,
        int(np.floor(n_windows * float(params.get("train_fraction", 0.70)))),
    )
    valid_size = max(
        1,
        int(np.floor(n_windows * float(params.get("valid_fraction", 0.15)))),
    )
    gap = max(0, int(params.get("split_gap_windows", 0)))
    valid_start = min(n_windows, train_end + gap)
    valid_end = min(n_windows, valid_start + valid_size)
    test_start = min(n_windows, valid_end + gap)
    test = indices[test_start:]
    if train_end <= 0 or valid_end <= valid_start or test.size == 0:
        raise ValueError("Checkpoint arguments produce an invalid train/valid/test split")
    return test


def graph_kwargs(params: dict, device: torch.device) -> dict[str, object]:
    lag_features = int(params.get("lag_residual_features", 4))
    persistence = bool(params.get("persistence_residual", True))
    target_lag_count = max(int(params.get("target_lag_feature_count", 4)), lag_features, int(persistence))
    return {
        "timesteps": int(params.get("timesteps", 4)),
        "predict_ahead": int(params.get("predict_ahead", 0)),
        "target_lag_feature_count": target_lag_count,
        "include_od_edges": bool(params.get("include_od_edges", True)),
        "temporal_lags": int(params.get("temporal_lags", 1)),
        "include_temporal_reverse_edges": bool(params.get("include_temporal_reverse_edges", False)),
        "edge_weight_transform": str(params.get("edge_weight_transform", "log1p")),
        "node_count_transform": str(params.get("node_count_transform", "log1p")),
        "include_od_node_features": bool(params.get("include_od_node_features", True)),
        "od_node_feature_transform": str(params.get("od_node_feature_transform", "log1p")),
        "include_node_context_features": bool(params.get("include_node_context_features", False)),
        "node_context_feature_transform": str(params.get("node_context_feature_transform", "log1p")),
        "include_graph_level_features": bool(params.get("include_graph_level_features", False)),
        "graph_level_feature_transform": str(params.get("graph_level_feature_transform", "log1p")),
        "device": device,
    }


def _checkpoint_is_bn(checkpoint: dict, params: dict) -> bool:
    state = checkpoint.get("state_dict") or {}
    return (
        checkpoint.get("artifact_schema") == "st_graphbeam_bn_v2"
        or "bn_semantics_version" in checkpoint
        or "_bn_semantics_version" in state
        or str(checkpoint.get("model_variant", "")).lower() == "bn"
        or checkpoint.get("model_class") == "STGraphBEAMBN"
        or str(params.get("model_variant", "")).lower() == "bn"
        or any(str(key).startswith("parent_logit_scorer") for key in state)
    )


def validate_bn_v2_checkpoint(
    checkpoint: dict,
    model: STGraphBEAMBN,
    graph_path: Path,
) -> None:
    graph_path = graph_path.resolve()
    expected = {
        "artifact_schema": "st_graphbeam_bn_v2",
        "bn_semantics_version": model.SEMANTICS_VERSION,
        "model_variant": "bn",
        "model_class": type(model).__name__,
        "float32_matmul_precision": "high",
        "parent_temperature_active": True,
        "parent_temperature_role": "categorical_posterior",
        "gumbel_relaxation_temperature": 1.0,
        "nll_estimator": "posterior_predictive_shared_mc_logmeanexp",
        "crps_estimator": "posterior_predictive_shared_mc_u_statistic",
        "conditional_nll_field": "conditional_nll",
        "conditional_crps_field": "conditional_crps",
        "validation_nll_estimator": "deterministic_latent_mean_conditional",
        "marginal_nll_field": "nll",
        "marginal_crps_field": "crps",
        "posterior_predictive_nll_alias": "posterior_predictive_nll",
        "posterior_predictive_crps_alias": "posterior_predictive_crps",
        "total_variance_estimator": (
            "mc_expected_conditional_plus_unbiased_joint_conditional_mean_variance"
        ),
    }
    mismatches = {
        key: (checkpoint.get(key), value)
        for key, value in expected.items()
        if checkpoint.get(key) != value
    }
    if mismatches:
        details = ", ".join(
            f"{key}={actual!r} (expected {expected_value!r})"
            for key, (actual, expected_value) in mismatches.items()
        )
        raise RuntimeError(f"Not a validated BN-v2 checkpoint: {details}")
    if int(checkpoint.get("posterior_predictive_samples", 0)) < 2:
        raise RuntimeError(
            "BN-v2 checkpoint has no valid posterior-predictive sample count"
        )
    final_metrics = checkpoint.get("final_metrics")
    if not isinstance(final_metrics, dict):
        raise RuntimeError("BN-v2 checkpoint has no final metric mapping")
    for canonical, alias, conditional in (
        ("nll", "posterior_predictive_nll", "conditional_nll"),
        ("crps", "posterior_predictive_crps", "conditional_crps"),
    ):
        values = [final_metrics.get(key) for key in (canonical, alias, conditional)]
        if any(value is None or not math.isfinite(float(value)) for value in values):
            raise RuntimeError(f"BN-v2 checkpoint lacks finite {canonical} score fields")
        if not math.isclose(
            float(values[0]),
            float(values[1]),
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            raise RuntimeError(
                f"BN-v2 checkpoint canonical {canonical} is not posterior-predictive"
            )
    state = checkpoint.get("state_dict")
    if not isinstance(state, dict):
        raise RuntimeError("BN-v2 checkpoint has no state_dict mapping")
    state_version = state.get("_bn_semantics_version")
    if (
        state_version is None
        or int(torch.as_tensor(state_version).item()) != model.SEMANTICS_VERSION
    ):
        raise RuntimeError("BN-v2 checkpoint state has the wrong semantics version")

    raw_params = checkpoint.get("args") or checkpoint.get("params")
    if not isinstance(raw_params, dict):
        raise RuntimeError("BN-v2 checkpoint has no complete args/params mapping")
    params = dict(raw_params)
    if str(params.get("model_variant", "")).lower() != "bn":
        raise RuntimeError("BN-v2 checkpoint arguments are not model_variant=bn")
    early_stop_metric = str(params.get("early_stop_metric", "nll"))
    expected_early_stop_field = (
        "conditional_nll" if early_stop_metric == "nll" else early_stop_metric
    )
    if checkpoint.get("early_stop_score_field") != expected_early_stop_field:
        raise RuntimeError(
            "BN-v2 checkpoint early-stop metadata disagrees with its stored arguments"
        )
    if "graph_path" not in params:
        raise RuntimeError("BN-v2 checkpoint arguments have no graph_path")

    def resolve_path(value: object) -> Path:
        path = Path(str(value))
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        return path.resolve()

    params_graph = resolve_path(params["graph_path"])
    stored_graph = resolve_path(checkpoint.get("graph_path", ""))
    if params_graph != graph_path or stored_graph != graph_path:
        raise RuntimeError(
            "BN-v2 checkpoint graph paths do not match the loaded graph artifact"
        )
    if int(params.get("seed", -1)) != int(checkpoint.get("seed", -2)):
        raise RuntimeError("BN-v2 checkpoint seed disagrees with its stored arguments")

    normalized_params = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in params.items()
    }
    normalized_params["graph_path"] = str(params_graph)
    expected_config_hash = hashlib.sha256(
        json.dumps(
            normalized_params,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ).encode("utf-8")
    ).hexdigest()
    if checkpoint.get("config_sha256") != expected_config_hash:
        raise RuntimeError(
            "BN-v2 checkpoint config hash does not match its stored arguments"
        )
    digest = hashlib.sha256()
    with graph_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    actual_graph_hash = digest.hexdigest()
    if checkpoint.get("graph_sha256") != actual_graph_hash:
        raise RuntimeError(
            "BN-v2 checkpoint graph hash does not match the loaded graph artifact"
        )


def build_model(params: dict, sample_graph, checkpoint: dict) -> STGraphBEAM:
    evidence_pooling = str(params.get("evidence_pooling", "softmax"))
    if evidence_pooling == "multi":
        evidence_pooling = "softmax"
    common = {
        "in_features": sample_graph.node_features.size(1),
        "num_concepts": int(params.get("num_concepts", 16)),
        "hidden_channels": int(params.get("hidden_channels", 64)),
        "gnn_layers": int(params.get("gnn_layers", 2)),
        "num_edge_types": sample_graph.num_edge_types,
        "distribution": str(params.get("distribution", "negative_binomial")),
        "prior_std": float(params.get("prior_std", 1.0)),
        "kl_weight": float(params.get("kl_weight", 1e-6)),
        "dropout": float(params.get("dropout", 0.0)),
        "effect_hidden_channels": int(params.get("effect_hidden_channels", 0)),
        "effect_layers": int(params.get("effect_layers", 1)),
        "lag_residual_features": int(params.get("lag_residual_features", 4)),
        "lag_residual_hidden_channels": int(params.get("lag_residual_hidden_channels", 0)),
        "persistence_residual": bool(params.get("persistence_residual", True)),
        "aggregation_mode": str(params.get("aggregation_mode", "mean")),
        "evidence_pooling": evidence_pooling,
    }
    if _checkpoint_is_bn(checkpoint, params):
        return STGraphBEAMBN(
            **common,
            latent_kl_weight=float(params.get("latent_kl_weight", 1e-3)),
            concept_kl_weight=(
                None if params.get("concept_kl_weight") is None else float(params.get("concept_kl_weight"))
            ),
            edge_kl_weight=None if params.get("edge_kl_weight") is None else float(params.get("edge_kl_weight")),
            concept_prior_std=float(params.get("concept_prior_std", 1.0)),
            edge_prior=str(params.get("edge_prior", "edge_weight")),
            parent_temperature=float(params.get("parent_temperature", 1.0)),
            sample_parents=bool(params.get("sample_parents", False)),
            concept_free_bits=float(params.get("concept_free_bits", 0.0)),
            edge_free_bits=float(params.get("edge_free_bits", 0.0)),
        )
    return STGraphBEAM(
        **common,
    )


def select_case(
    store: TemporalODGraphStore,
    model: STGraphBEAM,
    test_indices: np.ndarray,
    kwargs: dict[str, object],
    max_windows: int,
) -> tuple[int, int]:
    """Select a high-forecast case without consulting held-out outcomes."""

    candidates = test_indices[: max(1, min(int(max_windows), int(test_indices.size)))]
    best_score = -float("inf")
    best_start = int(candidates[0])
    best_node = 0
    with torch.no_grad():
        for start in candidates:
            graph = store.build_window(start_bin=int(start), **kwargs)
            output = model(graph)
            prediction = output.prediction.detach().cpu().numpy().reshape(-1)
            finite = np.flatnonzero(np.isfinite(prediction))
            if finite.size == 0:
                continue
            node = int(finite[np.argmax(prediction[finite])])
            score = float(prediction[node])
            if score > best_score:
                best_score = score
                best_start = int(start)
                best_node = node
    if not np.isfinite(best_score):
        raise RuntimeError("No finite prediction is available for case selection")
    return best_start, best_node


def grid_values(store: TemporalODGraphStore, values: np.ndarray) -> np.ndarray:
    rows = int(store.data["rows"])
    cols = int(store.data["cols"])
    grid = np.full((rows, cols), np.nan, dtype=np.float32)
    grid[np.asarray(store.data["node_rows"]), np.asarray(store.data["node_cols"])] = values.astype(np.float32)
    return grid


def plot_grid_panel(
    fig: plt.Figure,
    ax: plt.Axes,
    store: TemporalODGraphStore,
    values: np.ndarray,
    *,
    target_node: int,
    title: str,
    cmap: str,
    colorbar_label: str,
) -> None:
    colormap = plt.get_cmap(cmap).copy()
    colormap.set_bad(MISSING_COLOR)
    grid = grid_values(store, values)
    image = ax.imshow(
        grid,
        origin="lower",
        cmap=colormap,
        norm=positive_power_norm(grid),
        interpolation="nearest",
        rasterized=True,
    )
    target_row = int(np.asarray(store.data["node_rows"])[target_node])
    target_col = int(np.asarray(store.data["node_cols"])[target_node])
    ax.scatter(
        [target_col],
        [target_row],
        marker="x",
        s=30,
        linewidths=1.15,
        color=NEGATIVE_COLOR,
        zorder=5,
    )
    if title:
        ax.set_title(title, loc="left", pad=2.0, color=TEXT_COLOR)
    style_map_axis(ax)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.02)
    colorbar.outline.set_linewidth(0.4)
    colorbar.ax.tick_params(labelsize=5.2, length=1.8, width=0.4, pad=1.5)
    colorbar.set_label(colorbar_label, fontsize=5.4, labelpad=1)


def edge_type_label(edge_type: int) -> str:
    if edge_type == 0:
        return "self"
    if edge_type == 1:
        return "OD-flow"
    if edge_type >= 2:
        return "temporal"
    return "fallback"


def edge_type_color(edge_type: int) -> str:
    if edge_type == 0:
        return SELF_COLOR
    if edge_type == 1:
        return POSITIVE_COLOR
    if edge_type >= 2:
        return TEMPORAL_COLOR
    return NEUTRAL_COLOR


def evidence_records(
    store: TemporalODGraphStore,
    graph,
    output,
    *,
    target_node: int,
    concept_idx: int,
) -> list[dict[str, float | int | str]]:
    sources = output.evidence_edge_index[0].detach().cpu().numpy().astype(np.int64)
    local_targets = output.evidence_edge_index[1].detach().cpu().numpy().astype(np.int64)
    alpha = output.evidence_alpha.detach().cpu().numpy()
    mask = local_targets == int(target_node)
    if not np.any(mask):
        return []

    cell_index = graph.cell_index.detach().cpu().numpy().astype(np.int64)
    time_index = graph.time_index.detach().cpu().numpy().astype(np.int64)
    rows = np.asarray(store.data["node_rows"], dtype=np.float32)
    cols = np.asarray(store.data["node_cols"], dtype=np.float32)
    target_row = float(rows[target_node])
    target_col = float(cols[target_node])
    cell_size_km = float(store.grid_cell_size) / 1000.0

    aligned_types = getattr(output, "evidence_edge_type", None)
    aligned_weights = getattr(output, "evidence_route_weight", None)
    if (aligned_types is None) != (aligned_weights is None):
        raise RuntimeError("Evidence edge types and route weights must be reported together.")
    if aligned_types is not None:
        route_types = aligned_types.detach().cpu().numpy().astype(np.int64)
        route_weights = aligned_weights.detach().cpu().numpy().astype(np.float32)
        if route_types.shape != sources.shape or route_weights.shape != sources.shape:
            raise RuntimeError("Output-aligned evidence metadata does not match evidence routes.")
        records = []
        for src, weight, typ, graph_weight in zip(
            sources[mask],
            alpha[mask, concept_idx],
            route_types[mask],
            route_weights[mask],
            strict=True,
        ):
            src = int(src)
            cell = int(cell_index[src])
            records.append(
                {
                    "source_graph_node": src,
                    "cell": cell,
                    "time_index": int(time_index[src]),
                    "row": float(rows[cell]),
                    "col": float(cols[cell]),
                    "distance_km": float(
                        np.hypot(rows[cell] - target_row, cols[cell] - target_col) * cell_size_km
                    ),
                    "weight": float(weight),
                    "edge_type": int(typ),
                    "edge_label": edge_type_label(int(typ)),
                    "edge_weight": float(graph_weight),
                }
            )
        return sorted(records, key=lambda row: float(row["weight"]), reverse=True)

    edge_source = graph.edge_index[0].detach().cpu().numpy().astype(np.int64)
    edge_target = graph.edge_index[1].detach().cpu().numpy().astype(np.int64)
    edge_type = graph.edge_type.detach().cpu().numpy().astype(np.int64)
    edge_weight = graph.edge_weight.detach().cpu().numpy().astype(np.float32)
    target_graph_node = int(graph.target_node_index[target_node].detach().cpu().item())
    edge_lookup: dict[tuple[int, int], tuple[int, float]] = {}
    for src, dst, typ, weight in zip(edge_source, edge_target, edge_type, edge_weight, strict=False):
        key = (int(src), int(dst))
        current = edge_lookup.get(key)
        if current is None or float(weight) > current[1]:
            edge_lookup[key] = (int(typ), float(weight))

    aggregated: dict[int, dict[str, float | int | str]] = {}
    for src, weight in zip(sources[mask], alpha[mask, concept_idx], strict=False):
        src = int(src)
        cell = int(cell_index[src])
        time = int(time_index[src])
        typ, graph_weight = edge_lookup.get((src, target_graph_node), (-1, float("nan")))
        distance = float(np.hypot(rows[cell] - target_row, cols[cell] - target_col) * cell_size_km)
        current = aggregated.get(src)
        if current is None:
            aggregated[src] = {
                "source_graph_node": src,
                "cell": cell,
                "time_index": time,
                "row": float(rows[cell]),
                "col": float(cols[cell]),
                "distance_km": distance,
                "weight": float(weight),
                "edge_type": int(typ),
                "edge_label": edge_type_label(int(typ)),
                "edge_weight": float(graph_weight),
            }
        else:
            current["weight"] = float(current["weight"]) + float(weight)
            current["edge_weight"] = max(float(current["edge_weight"]), float(graph_weight))

    return sorted(aggregated.values(), key=lambda row: float(row["weight"]), reverse=True)


def evidence_footprint(store: TemporalODGraphStore, records: list[dict[str, float | int | str]]) -> np.ndarray:
    footprint = np.zeros(store.node_count, dtype=np.float32)
    for row in records:
        footprint[int(row["cell"])] += float(row["weight"])
    return footprint


def collect_concept_effect_samples(
    store: TemporalODGraphStore,
    model: STGraphBEAM,
    test_indices: np.ndarray,
    kwargs: dict[str, object],
    *,
    concept_idx: int,
    max_windows: int = 32,
    max_samples: int = 6000,
) -> tuple[np.ndarray, np.ndarray]:
    candidates = test_indices[: max(1, min(int(max_windows), int(test_indices.size)))]
    pieces: list[np.ndarray] = []
    effect_pieces: list[np.ndarray] = []
    with torch.no_grad():
        for start in candidates:
            graph = store.build_window(start_bin=int(start), **kwargs)
            output = model(graph)
            z = output.concept_z.detach().cpu().numpy()
            if z.ndim == 3:
                pieces.append(z[:, concept_idx, :])
            else:
                pieces.append(z[:, concept_idx : concept_idx + 1])
            effect = output.concept_contributions[:, concept_idx, 0]
            if isinstance(model, STGraphBEAMBN):
                concept_value = output.concept_z[:, concept_idx : concept_idx + 1]
                zero_effect = model.concept_heads[concept_idx](
                    torch.zeros_like(concept_value)
                )[:, 0]
                effect = effect - zero_effect
            effect_pieces.append(effect.detach().cpu().numpy())
    if not pieces:
        return np.empty((0, 1), dtype=np.float32), np.empty((0,), dtype=np.float32)
    values = np.concatenate(pieces, axis=0).astype(np.float32, copy=False)
    effects = np.concatenate(effect_pieces, axis=0).astype(np.float32, copy=False)
    if values.shape[0] > max_samples:
        rng = np.random.default_rng(13)
        idx = rng.choice(values.shape[0], size=max_samples, replace=False)
        idx = np.sort(idx)
        values = values[idx]
        effects = effects[idx]
    return values, effects


def build_bn_v2_link_ledger(model: STGraphBEAMBN, output, target_node: int) -> dict[str, object]:
    """Reconstruct all BN-v2 likelihood-link parameters from reported terms."""

    if int(getattr(model, "SEMANTICS_VERSION", -1)) != 2:
        raise ValueError("build_bn_v2_link_ledger requires BN semantics v2")
    target = int(target_node)
    final = output.distribution_params[target].detach()
    raw_bias = model.bias.detach().to(device=final.device, dtype=final.dtype)
    raw_concept = output.concept_contributions[target].detach()
    zero_effects = []
    with torch.no_grad():
        for concept_idx, head in enumerate(model.concept_heads):
            concept_value = output.concept_z[
                target : target + 1, concept_idx : concept_idx + 1
            ]
            zero_effects.append(head(torch.zeros_like(concept_value))[0].detach())
    concept_zero = torch.stack(zero_effects, dim=0)
    concept = raw_concept - concept_zero
    bias = raw_bias + concept_zero.sum(dim=0)
    lag = torch.zeros_like(final)
    if output.lag_residual is not None:
        lag[0] = output.lag_residual[target, 0].detach()
    persistence = torch.zeros_like(final)
    if output.persistence_link_contribution is not None:
        persistence[0] = output.persistence_link_contribution[target].detach()
    reconstructed = bias + concept.sum(dim=0) + lag + persistence
    closure = float((reconstructed - final).abs().max().cpu().item())
    tolerance = 2e-5 * max(1.0, float(final.abs().max().cpu().item()))
    if closure > tolerance:
        raise RuntimeError(
            f"BN-v2 link ledger does not close: max_abs={closure:.6g}, tolerance={tolerance:.6g}"
        )

    persistence_mean_effect = (
        0.0
        if output.persistence_residual is None
        else float(output.persistence_residual[target].detach().cpu().item())
    )
    prediction = float(output.prediction[target].detach().cpu().item())
    persistence_mean_fraction = (
        persistence_mean_effect / prediction if abs(prediction) > 1e-12 else float("nan")
    )
    return {
        "bias": bias.cpu().numpy(),
        "raw_bias": raw_bias.cpu().numpy(),
        "concept": concept.cpu().numpy(),
        "raw_concept": raw_concept.cpu().numpy(),
        "concept_zero": concept_zero.cpu().numpy(),
        "lag": lag.cpu().numpy(),
        "persistence": persistence.cpu().numpy(),
        "final": final.cpu().numpy(),
        "reconstructed": reconstructed.cpu().numpy(),
        "closure_max_abs": closure,
        "persistence_mean_effect": persistence_mean_effect,
        "persistence_mean_fraction": persistence_mean_fraction,
    }


def plot_contribution_ledger(
    ax: plt.Axes,
    contributions: np.ndarray,
    *,
    lag_residual: float,
    persistence_residual: float,
    top_concepts: np.ndarray,
    title: str | None = "Additive effect decomposition",
    include_lag: bool = True,
    link_ledger: dict[str, object] | None = None,
) -> None:
    displayed = [int(idx) for idx in top_concepts[:6]]
    labels = [f"C{idx}" for idx in displayed]
    values = [float(contributions[idx]) for idx in displayed]
    ledger_note = ""
    if link_ledger is not None:
        concept_values = np.asarray(link_ledger["concept"], dtype=np.float64)[:, 0]
        values = [float(concept_values[idx]) for idx in displayed]
        if len(displayed) < concept_values.size:
            labels.append("Other C")
            values.append(float(concept_values.sum() - concept_values[displayed].sum()))
        ledger_note = (
            rf"ledger: bias {float(np.asarray(link_ledger['bias'])[0]):+.2f}; "
            rf"lag {float(np.asarray(link_ledger['lag'])[0]):+.2f}; "
            rf"persistence {float(np.asarray(link_ledger['persistence'])[0]):+.2f}"
            "\n"
            rf"link total {float(np.asarray(link_ledger['final'])[0]):+.2f}; "
            rf"closure error {float(link_ledger['closure_max_abs']):.1e}"
        )
    elif include_lag and abs(float(lag_residual)) > 1e-6:
        labels.append("Lag")
        values.append(float(lag_residual))
    labels = labels[::-1]
    values = values[::-1]
    colors = [POSITIVE_COLOR if value >= 0 else NEGATIVE_COLOR for value in values]
    bars = ax.barh(
        np.arange(len(values)),
        values,
        color=colors,
        height=0.56,
        edgecolor="white",
        linewidth=0.35,
    )
    ax.bar_label(bars, fmt="%+.2f", padding=2, fontsize=5.0, color=TEXT_COLOR)
    ax.margins(x=0.18)
    ax.axvline(0.0, color="#343434", linewidth=0.65)
    ax.set_yticks(np.arange(len(values)), labels=labels)
    if link_ledger is not None:
        ax.set_xlabel(f"Zero-anchored contribution to first likelihood-link parameter\n{ledger_note}")
    else:
        ax.set_xlabel("Contribution to pre-link mean")
    if title:
        ax.set_title(title, loc="left", pad=2.0)
    style_numeric_axis(ax, axis="x")
    if link_ledger is None and not include_lag and abs(float(lag_residual)) > 1e-6:
        ax.text(
            0.99,
            0.04,
            (
                rf"lag (link scale): {lag_residual:+.1f}"
                "\n"
                rf"persistence (mean scale): {persistence_residual:+.1f}"
            ),
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=5.35,
            color=MUTED_TEXT,
        )


def source_bucket_profile(records: list[dict[str, float | int | str]], *, timesteps: int) -> np.ndarray:
    buckets = np.zeros(5, dtype=np.float32)
    for row in records:
        edge_type = int(row["edge_type"])
        lag = int(row["time_index"]) - (int(timesteps) - 1)
        distance = float(row["distance_km"])
        weight = float(row["weight"])
        if edge_type >= 2:
            if lag >= -1:
                buckets[3] += weight
            else:
                buckets[4] += weight
        elif distance <= 1.5:
            buckets[0] += weight
        elif distance <= 5.0:
            buckets[1] += weight
        else:
            buckets[2] += weight
    total = float(buckets.sum())
    if total > 0.0:
        buckets /= total
    return buckets


def plot_concept_source_matrix(
    ax: plt.Axes,
    store: TemporalODGraphStore,
    graph,
    output,
    *,
    target_node: int,
    top_concepts: np.ndarray,
    contributions: np.ndarray | None = None,
    max_concepts: int = 6,
) -> None:
    timesteps = int(graph.time_index.max().detach().cpu().item()) + 1
    if contributions is None:
        contributions = (
            output.concept_contributions[target_node, :, 0].detach().cpu().numpy()
        )
    shown = [int(idx) for idx in top_concepts[:max_concepts]]
    matrix = []
    row_labels = []
    for idx in shown:
        records = evidence_records(store, graph, output, target_node=target_node, concept_idx=idx)
        matrix.append(source_bucket_profile(records, timesteps=timesteps))
        row_labels.append(rf"C{idx} ({contributions[idx]:+.2f})")
    if not matrix:
        ax.text(0.5, 0.5, "No source attribution", transform=ax.transAxes, ha="center", va="center")
        ax.set_axis_off()
        return
    matrix_arr = np.vstack(matrix)
    image = ax.imshow(matrix_arr, cmap="Blues", vmin=0.0, vmax=max(0.01, float(matrix_arr.max())), aspect="auto")
    col_labels = ["local\nflow", "near\nflow", "distant\nflow", "recent\ntemporal", "older\ntemporal"]
    ax.set_xticks(np.arange(len(col_labels)), labels=col_labels)
    ax.set_yticks(np.arange(len(row_labels)), labels=row_labels)
    ax.tick_params(axis="both", length=0, pad=2.0)
    for row_idx in range(matrix_arr.shape[0]):
        for col_idx in range(matrix_arr.shape[1]):
            value = float(matrix_arr[row_idx, col_idx])
            if value < 0.06:
                continue
            color = "white" if value > 0.5 * float(matrix_arr.max()) else TEXT_COLOR
            ax.text(col_idx, row_idx, f"{100.0 * value:.0f}", ha="center", va="center", fontsize=6.0, color=color)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.45)
        spine.set_color("#C9CDD3")
    ax.set_xlabel("Source category")
    ax.set_ylabel("Concept effect")
    colorbar = ax.figure.colorbar(image, ax=ax, fraction=0.046, pad=0.025)
    colorbar.outline.set_linewidth(0.4)
    colorbar.ax.tick_params(labelsize=5.3, length=1.8, width=0.4, pad=1.5)
    colorbar.set_label("share", fontsize=5.5, labelpad=1)


def plot_evidence_graph(
    ax: plt.Axes,
    records: list[dict[str, float | int | str]],
    *,
    timesteps: int,
    concept_idx: int,
    max_sources: int = 28,
) -> None:
    shown = records[:max_sources]
    if not shown:
        ax.text(0.5, 0.5, "No source observations", transform=ax.transAxes, ha="center", va="center", fontsize=8)
        ax.set_axis_off()
        return
    weights = np.asarray([float(row["weight"]) for row in shown], dtype=np.float32)
    max_weight = float(weights.max()) if weights.size else 1.0
    max_weight = max(max_weight, 1e-9)
    x_shift = -0.62
    target_x = 0.14
    target_y = 0.0
    for row, weight in zip(shown, weights, strict=False):
        source_x = int(row["time_index"]) - (int(timesteps) - 1) + x_shift
        source_y = float(row["distance_km"])
        norm = float(weight) / max_weight
        color = edge_type_color(int(row["edge_type"]))
        ax.plot(
            [source_x, target_x],
            [source_y, target_y],
            color=color,
            linewidth=0.25 + 1.65 * norm,
            alpha=0.16 + 0.56 * norm,
            zorder=1,
        )
    source_xs = [int(row["time_index"]) - (int(timesteps) - 1) + x_shift for row in shown]
    source_ys = [float(row["distance_km"]) for row in shown]
    source_colors = [edge_type_color(int(row["edge_type"])) for row in shown]
    source_sizes = [9.0 + 92.0 * float(row["weight"]) / max_weight for row in shown]
    ax.scatter(source_xs, source_ys, s=source_sizes, c=source_colors, edgecolors="white", linewidths=0.3, zorder=3)
    ax.scatter(
        [target_x],
        [target_y],
        marker="*",
        s=58,
        color=NEGATIVE_COLOR,
        edgecolors="white",
        linewidths=0.35,
        zorder=4,
    )
    ax.text(target_x, target_y + 0.18, "target", ha="center", va="bottom", fontsize=5.8, color=MUTED_TEXT)
    time_ticks = list(range(-(int(timesteps) - 1), 1))
    xticks = [tick + x_shift for tick in time_ticks] + [target_x]
    xlabels = [f"t{lag}" if lag < 0 else "t" for lag in time_ticks] + ["t+1"]
    ax.set_xticks(xticks, xlabels)
    ax.set_xlim(min(time_ticks) + x_shift - 0.08, 1.13)
    ax.set_ylim(-0.08, max(source_ys) + 0.55)
    ax.set_xlabel("Input bin")
    ax.set_ylabel("Distance to target (km)")
    ax.set_title(f"Source observations for C{concept_idx}", loc="left", pad=2.0)
    style_numeric_axis(ax)
    present_types = []
    seen_labels = set()
    for edge_type in sorted({int(row["edge_type"]) for row in shown}, key=lambda value: (value < 0, value)):
        label = edge_type_label(edge_type)
        if label in seen_labels:
            continue
        present_types.append(edge_type)
        seen_labels.add(label)
    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color=edge_type_color(edge_type),
            label=edge_type_label(edge_type),
            markersize=3.4,
            linewidth=0.9,
        )
        for edge_type in present_types
    ]
    ax.legend(handles=handles, loc="upper right", handlelength=1.2, borderpad=0.1)
    ax.text(
        0.02,
        0.96,
        "size: attribution probability",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=5.6,
        color=MUTED_TEXT,
    )


def evidence_profile_matrix(
    records: list[dict[str, float | int | str]],
    *,
    timesteps: int,
) -> tuple[np.ndarray, list[str], list[str]]:
    def bucket(edge_type: int) -> int:
        if edge_type == 0:
            return 0
        if edge_type == 1:
            return 1
        return 2

    present_buckets = {bucket(int(row["edge_type"])) for row in records}
    edge_types = [edge_type for edge_type in [0, 1, 2] if edge_type in present_buckets]
    if not edge_types:
        edge_types = [1]
    lags = list(range(-(int(timesteps) - 1), 1))
    matrix = np.zeros((len(edge_types), len(lags)), dtype=np.float32)
    type_to_row = {edge_type: idx for idx, edge_type in enumerate(edge_types)}
    lag_to_col = {lag: idx for idx, lag in enumerate(lags)}
    for row in records:
        lag = int(row["time_index"]) - (int(timesteps) - 1)
        if lag not in lag_to_col:
            continue
        matrix[type_to_row[bucket(int(row["edge_type"]))], lag_to_col[lag]] += float(row["weight"])
    total = float(matrix.sum())
    if total > 0.0:
        matrix /= total
    row_labels = [edge_type_label(edge_type) for edge_type in edge_types]
    col_labels = [f"t{lag}" if lag < 0 else "t" for lag in lags]
    return matrix, row_labels, col_labels


def plot_evidence_profile(
    ax: plt.Axes,
    records: list[dict[str, float | int | str]],
    *,
    timesteps: int,
    concept_idx: int,
) -> None:
    matrix, row_labels, col_labels = evidence_profile_matrix(records, timesteps=timesteps)
    image = ax.imshow(matrix, cmap="Blues", vmin=0.0, vmax=max(0.01, float(matrix.max())), aspect="auto")
    ax.set_xticks(np.arange(len(col_labels)), labels=col_labels)
    ax.set_yticks(np.arange(len(row_labels)), labels=row_labels)
    ax.set_xlabel("Input bin")
    ax.set_ylabel("Edge type")
    ax.tick_params(axis="both", length=0, pad=2.0)
    for row_idx in range(matrix.shape[0]):
        for col_idx in range(matrix.shape[1]):
            value = float(matrix[row_idx, col_idx])
            if value < 0.025:
                continue
            color = "white" if value > 0.5 * float(matrix.max()) else TEXT_COLOR
            ax.text(col_idx, row_idx, f"{100.0 * value:.0f}", ha="center", va="center", fontsize=6.0, color=color)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.45)
        spine.set_color("#C9CDD3")
    ax.text(
        0.0,
        1.03,
        f"Dominant concept C{concept_idx}; cells show attribution probability (%)",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=5.6,
        color=MUTED_TEXT,
    )
    colorbar = ax.figure.colorbar(image, ax=ax, fraction=0.046, pad=0.025)
    colorbar.outline.set_linewidth(0.4)
    colorbar.ax.tick_params(labelsize=5.3, length=1.8, width=0.4, pad=1.5)
    colorbar.set_label("Attribution share", fontsize=5.5, labelpad=1)


def plot_effect_trace(
    ax: plt.Axes,
    *,
    descriptors: np.ndarray,
    sample_effects: np.ndarray,
    local_x: float,
    local_effect: float,
    concept_idx: int,
) -> None:
    if descriptors.ndim == 1:
        descriptors = descriptors.reshape(-1, 1)
    x_values = descriptors[:, 0] if descriptors.size else np.empty((0,), dtype=np.float32)
    effects = np.asarray(sample_effects, dtype=np.float32)
    if x_values.size and effects.size:
        ax.scatter(x_values, effects, s=3.4, color=POSITIVE_COLOR, alpha=0.10, linewidths=0, rasterized=True)
        order = np.argsort(x_values)
        sorted_x = x_values[order]
        sorted_effects = effects[order]
        bins = np.linspace(float(sorted_x.min()), float(sorted_x.max()) + 1e-8, 13)
        centers = []
        medians = []
        for left, right in zip(bins[:-1], bins[1:], strict=False):
            mask = (sorted_x >= left) & (sorted_x <= right)
            if np.any(mask):
                centers.append((left + right) / 2.0)
                medians.append(float(np.median(sorted_effects[mask])))
        if centers:
            ax.plot(centers, medians, color=TEXT_COLOR, linewidth=1.0)
    ax.scatter([local_x], [local_effect], s=25, marker="o", color=NEGATIVE_COLOR, edgecolors="white", linewidths=0.4, zorder=3)
    ax.axvline(local_x, color=NEGATIVE_COLOR, linewidth=0.7, alpha=0.55)
    ax.set_title(f"Effect curve for C{concept_idx}", loc="left", pad=2.0)
    ax.set_xlabel("Concept activation")
    ax.set_ylabel("Pre-link mean effect")
    style_numeric_axis(ax)


def make_intelligibility_report(
    *,
    store: TemporalODGraphStore,
    model: STGraphBEAM,
    graph,
    output,
    descriptors: np.ndarray,
    sample_effects: np.ndarray,
    target: np.ndarray,
    target_node: int,
    top_concepts: np.ndarray,
    primary_concept: int,
    lag_residual: float,
    persistence_residual: float,
    mean: float,
    interval_low: float,
    interval_high: float,
    zero_prob: float,
    timestamp: str,
    case_label: str,
    path: Path,
    link_ledger: dict[str, object] | None = None,
) -> None:
    contributions = (
        np.asarray(link_ledger["concept"], dtype=np.float64)[:, 0]
        if link_ledger is not None
        else output.concept_contributions[target_node, :, 0].detach().cpu().numpy()
    )
    records = evidence_records(store, graph, output, target_node=target_node, concept_idx=primary_concept)
    local_z = output.concept_z[target_node, primary_concept].detach().cpu().numpy()
    if np.asarray(local_z).ndim == 0:
        local_z = np.asarray([local_z], dtype=np.float32)
    local_x = float(np.asarray(local_z, dtype=np.float32).reshape(-1)[0])
    local_effect = float(contributions[primary_concept])

    set_academic_style(base_font_size=7.0)
    fig = plt.figure(figsize=(7.05, 3.28), constrained_layout=True)
    grid = GridSpec(2, 3, figure=fig, width_ratios=[1.0, 1.16, 1.34], height_ratios=[1.0, 1.0])
    ax_target = fig.add_subplot(grid[0, 0])
    ax_footprint = fig.add_subplot(grid[1, 0])
    ax_ledger = fig.add_subplot(grid[0, 1])
    ax_effect = fig.add_subplot(grid[1, 1])
    ax_source_matrix = fig.add_subplot(grid[0, 2])
    ax_graph = fig.add_subplot(grid[1, 2])

    plot_grid_panel(
        fig,
        ax_target,
        store,
        target,
        target_node=target_node,
        title="(a) Observed target demand",
        cmap="magma_r",
        colorbar_label="count",
    )
    ax_target.text(
        0.0,
        -0.11,
        (
            f"{case_label} {store.time_bin_size:g}h, {timestamp}\n"
            rf"$y={target[target_node]:.1f}$, $\hat\mu_{{PP}}={mean:.1f}$, PP 95% [{interval_low:.1f}, {interval_high:.1f}], "
            rf"$P(Y=0)={zero_prob:.2f}$"
        ),
        transform=ax_target.transAxes,
        ha="left",
        va="top",
        fontsize=5.35,
        color=MUTED_TEXT,
    )
    plot_grid_panel(
        fig,
        ax_footprint,
        store,
        evidence_footprint(store, records),
        target_node=target_node,
        title=f"(d) Source locations for C{primary_concept}",
        cmap="PuBu",
        colorbar_label="attribution",
    )
    plot_contribution_ledger(
        ax_ledger,
        contributions,
        lag_residual=lag_residual,
        persistence_residual=persistence_residual,
        top_concepts=top_concepts,
        include_lag=False,
        link_ledger=link_ledger,
    )
    plot_effect_trace(
        ax_effect,
        descriptors=descriptors,
        sample_effects=sample_effects,
        local_x=local_x,
        local_effect=local_effect,
        concept_idx=primary_concept,
    )
    plot_concept_source_matrix(
        ax_source_matrix,
        store,
        graph,
        output,
        target_node=target_node,
        top_concepts=top_concepts,
        contributions=contributions,
    )
    plot_evidence_graph(
        ax_graph,
        records,
        timesteps=int(graph.time_index.max().detach().cpu().item()) + 1,
        concept_idx=primary_concept,
        max_sources=18,
    )
    ax_ledger.set_title("(b) Additive contributions", loc="left", pad=2.0)
    ax_source_matrix.set_title("(c) Source attribution by concept", loc="left", pad=2.0)
    ax_graph.set_title(f"(f) Source observations for C{primary_concept}", loc="left", pad=2.0)
    ax_effect.set_title(f"(e) Effect curve for C{primary_concept}", loc="left", pad=2.0)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def save_intelligibility_panels(
    *,
    store: TemporalODGraphStore,
    graph,
    output,
    descriptors: np.ndarray,
    sample_effects: np.ndarray,
    target: np.ndarray,
    target_node: int,
    top_concepts: np.ndarray,
    primary_concept: int,
    lag_residual: float,
    persistence_residual: float,
    mean: float,
    interval_low: float,
    interval_high: float,
    zero_prob: float,
    timestamp: str,
    case_label: str,
    panel_dir: Path,
    panel_prefix: str = "st_graphbeam_case",
    link_ledger: dict[str, object] | None = None,
) -> dict[str, Path]:
    contributions = (
        np.asarray(link_ledger["concept"], dtype=np.float64)[:, 0]
        if link_ledger is not None
        else output.concept_contributions[target_node, :, 0].detach().cpu().numpy()
    )
    records = evidence_records(store, graph, output, target_node=target_node, concept_idx=primary_concept)
    local_z = output.concept_z[target_node, primary_concept].detach().cpu().numpy()
    if np.asarray(local_z).ndim == 0:
        local_z = np.asarray([local_z], dtype=np.float32)
    local_x = float(np.asarray(local_z, dtype=np.float32).reshape(-1)[0])
    local_effect = float(contributions[primary_concept])

    set_academic_style(base_font_size=7.0)
    panel_dir.mkdir(parents=True, exist_ok=True)
    prefix = str(panel_prefix).strip() or "st_graphbeam_case"
    paths = {
        "target": panel_dir / f"{prefix}_target.pdf",
        "ledger": panel_dir / f"{prefix}_ledger.pdf",
        "evidence_profile": panel_dir / f"{prefix}_evidence_profile.pdf",
        "concept_source_matrix": panel_dir / f"{prefix}_concept_source_matrix.pdf",
        "footprint": panel_dir / f"{prefix}_evidence_footprint.pdf",
        "effect_trace": panel_dir / f"{prefix}_effect_trace.pdf",
    }

    fig, ax = plt.subplots(figsize=(2.35, 1.95), constrained_layout=True)
    plot_grid_panel(
        fig,
        ax,
        store,
        target,
        target_node=target_node,
        title="",
        cmap="magma_r",
        colorbar_label="count",
    )
    ax.text(
        0.0,
        -0.12,
        (
            f"{case_label} {store.time_bin_size:g}h, {timestamp}\n"
            rf"$y={target[target_node]:.1f}$, $\hat\mu_{{PP}}={mean:.1f}$, "
            rf"PP 95% [{interval_low:.1f}, {interval_high:.1f}], $P_{{PP}}(Y=0)={zero_prob:.2f}$"
        ),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=5.45,
        color=MUTED_TEXT,
    )
    fig.savefig(paths["target"])
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(2.55, 1.95), constrained_layout=True)
    plot_contribution_ledger(
        ax,
        contributions,
        lag_residual=lag_residual,
        persistence_residual=persistence_residual,
        top_concepts=top_concepts,
        title=None,
        include_lag=False,
        link_ledger=link_ledger,
    )
    fig.savefig(paths["ledger"])
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(2.65, 1.95), constrained_layout=True)
    plot_evidence_profile(
        ax,
        records,
        timesteps=int(graph.time_index.max().detach().cpu().item()) + 1,
        concept_idx=primary_concept,
    )
    fig.savefig(paths["evidence_profile"])
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(2.85, 1.95), constrained_layout=True)
    plot_concept_source_matrix(
        ax,
        store,
        graph,
        output,
        target_node=target_node,
        top_concepts=top_concepts,
        contributions=contributions,
    )
    ax.set_title("")
    fig.savefig(paths["concept_source_matrix"])
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(2.35, 1.95), constrained_layout=True)
    plot_grid_panel(
        fig,
        ax,
        store,
        evidence_footprint(store, records),
        target_node=target_node,
        title="",
        cmap="PuBu",
        colorbar_label="weight",
    )
    fig.savefig(paths["footprint"])
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(2.55, 1.95), constrained_layout=True)
    plot_effect_trace(
        ax,
        descriptors=descriptors,
        sample_effects=sample_effects,
        local_x=local_x,
        local_effect=local_effect,
        concept_idx=primary_concept,
    )
    ax.set_title("")
    fig.savefig(paths["effect_trace"])
    plt.close(fig)
    return paths


def write_summary(path: Path, row: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)


def predictive_count_interval(
    distribution,
    *,
    target_node: int,
    confidence: float = 0.95,
    max_support: int = 200_000,
) -> tuple[float, float, str]:
    """Return exact conditional quantiles for one model forward."""

    if not hasattr(distribution, "log_prob") or not hasattr(distribution, "mean"):
        raise TypeError("distribution must expose log_prob and mean")
    mean_tensor = distribution.mean.detach()
    variance_tensor = distribution.variance.detach() if hasattr(distribution, "variance") else mean_tensor.clamp_min(1.0)
    mean = float(mean_tensor.reshape(-1)[int(target_node)].cpu().item())
    variance = float(variance_tensor.reshape(-1)[int(target_node)].clamp_min(1.0).cpu().item())
    std = float(np.sqrt(max(variance, 1.0)))
    device = mean_tensor.device
    lower_q = (1.0 - float(confidence)) / 2.0
    upper_q = 1.0 - lower_q
    upper = int(max(64, np.ceil(mean + 8.0 * std + 25.0)))
    upper = min(upper, int(max_support))

    while True:
        support = torch.arange(0, upper + 1, device=device, dtype=mean_tensor.dtype).view(-1, 1)
        with torch.no_grad():
            log_prob = distribution.log_prob(support)
            probs = torch.exp(log_prob[:, int(target_node)]).detach().cpu()
            cdf = torch.cumsum(probs, dim=0)
        if float(cdf[-1].item()) >= upper_q or upper >= int(max_support):
            break
        upper = min(int(max_support), max(upper + 1, upper * 2))

    if not torch.isfinite(cdf).all() or float(cdf[-1].item()) <= 0.0:
        low = max(0.0, mean - 1.96 * std)
        high = mean + 1.96 * std
        return float(low), float(high), "conditional_normal_fallback"
    cdf = cdf / cdf[-1].clamp_min(1e-12)
    low_idx = int(torch.searchsorted(cdf, torch.tensor(lower_q), right=False).item())
    high_idx = int(torch.searchsorted(cdf, torch.tensor(upper_q), right=False).item())
    return float(low_idx), float(high_idx), "conditional_predictive_quantile"


def posterior_predictive_mc_components(
    model: STGraphBEAMBN,
    graph,
    *,
    target_node: int,
    sample_count: int,
    seed: int,
) -> dict[str, float | int | str]:
    if int(sample_count) < 2:
        raise ValueError("posterior_predictive_samples must be at least 2")
    device = graph.node_features.device
    cuda_devices = []
    if device.type == "cuda":
        cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()]
    with torch.random.fork_rng(devices=cuda_devices):
        torch.random.default_generator.manual_seed(int(seed))
        if cuda_devices:
            with torch.cuda.device(cuda_devices[0]):
                torch.cuda.manual_seed(int(seed))
        components = model.posterior_predictive_components(
            graph,
            sample_count=int(sample_count),
            return_draws=True,
        )

    def target_value(name: str) -> float:
        return float(components[name].reshape(-1)[int(target_node)].detach().cpu().item())

    expected_conditional = max(0.0, target_value("expected_conditional_variance"))
    latent_only = max(
        0.0, target_value("latent_only_conditional_mean_variance")
    )
    parameter_only = max(
        0.0, target_value("parameter_only_conditional_mean_variance")
    )
    joint_mean = max(0.0, target_value("joint_conditional_mean_variance"))
    predictive = max(0.0, target_value("posterior_predictive_variance"))
    predictive_mean = target_value("posterior_predictive_mean")
    predictive_zero_probability = target_value(
        "posterior_predictive_zero_probability"
    )
    draws = (
        components["posterior_predictive_draws"][:, int(target_node)]
        .detach()
        .cpu()
        .reshape(-1)
        .sort()
        .values
    )
    lower_index = max(0, math.ceil(0.025 * draws.numel()) - 1)
    upper_index = max(0, math.ceil(0.975 * draws.numel()) - 1)
    return {
        "posterior_predictive_mc_samples": int(sample_count),
        "posterior_predictive_mc_seed": int(seed),
        "posterior_predictive_mc_rng": "torch_cpu_and_active_cuda",
        "posterior_predictive_mc_expected_conditional_variance": expected_conditional,
        "posterior_predictive_mc_latent_only_conditional_mean_variance": latent_only,
        "posterior_predictive_mc_parameter_only_conditional_mean_variance": parameter_only,
        "posterior_predictive_mc_joint_conditional_mean_variance": joint_mean,
        "posterior_predictive_mc_identity": (
            "expected_conditional_variance_plus_joint_conditional_mean_variance"
        ),
        "posterior_predictive_mc_variance": predictive,
        "posterior_predictive_mc_std": float(np.sqrt(predictive)),
        "posterior_predictive_mean": predictive_mean,
        "posterior_predictive_interval_low_95": float(draws[lower_index].item()),
        "posterior_predictive_interval_high_95": float(draws[upper_index].item()),
        "posterior_predictive_interval_method": (
            "empirical_joint_posterior_predictive_draw_quantile"
        ),
        "posterior_predictive_zero_probability": predictive_zero_probability,
    }


def main() -> int:
    args = parse_args()
    checkpoint = load_checkpoint(args.checkpoint)
    params = dict(checkpoint.get("params") or checkpoint.get("args") or {})
    graph_path = Path(checkpoint.get("graph_path", params.get("graph_path", "")))
    if not graph_path.is_absolute():
        graph_path = PROJECT_ROOT / graph_path
    if not graph_path.exists():
        raise FileNotFoundError(f"Missing graph file: {graph_path}")

    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    store = TemporalODGraphStore(graph_path)
    kwargs = graph_kwargs(params, device)
    test_indices = split_test_windows(store, params)
    if test_indices.size == 0:
        raise ValueError("No test windows available for case-study selection.")
    sample_graph = store.build_window(start_bin=int(test_indices[0]), **kwargs)
    model = build_model(params, sample_graph, checkpoint).to(device)
    if isinstance(model, STGraphBEAMBN):
        validate_bn_v2_checkpoint(checkpoint, model, graph_path)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    if (args.start_bin is None) != (args.target_node is None):
        raise ValueError("start_bin and target_node must be specified together")
    if args.start_bin is None:
        start_bin, target_node = select_case(store, model, test_indices, kwargs, args.max_candidate_windows)
        case_selection = "max_predicted_mean_without_outcome_access"
    else:
        start_bin = int(args.start_bin)
        target_node = int(args.target_node)
        case_selection = "pre_specified_start_bin_and_target"

    graph = store.build_window(start_bin=start_bin, **kwargs)
    with torch.no_grad():
        output = model(graph)
    link_ledger = (
        build_bn_v2_link_ledger(model, output, target_node)
        if isinstance(model, STGraphBEAMBN)
        else None
    )
    posterior_predictive = (
        posterior_predictive_mc_components(
            model,
            graph,
            target_node=target_node,
            sample_count=args.posterior_predictive_samples,
            seed=args.posterior_predictive_seed,
        )
        if isinstance(model, STGraphBEAMBN)
        else {}
    )

    target = graph.target.detach().cpu().numpy().reshape(-1)
    prediction = output.prediction.detach().cpu().numpy().reshape(-1)
    aleatoric = np.sqrt(output.aleatoric.detach().cpu().numpy().reshape(-1).clip(min=0.0))
    raw_contributions = output.concept_contributions[
        target_node, :, 0
    ].detach().cpu().numpy()
    contributions = (
        np.asarray(link_ledger["concept"], dtype=np.float64)[:, 0]
        if link_ledger is not None
        else raw_contributions
    )
    top_concepts = np.argsort(-np.abs(contributions))[: min(8, contributions.size)]
    primary_concept = int(top_concepts[0])
    lag_residual = (
        float(output.lag_residual[target_node, 0].detach().cpu().item()) if output.lag_residual is not None else 0.0
    )
    persistence_residual = (
        float(output.persistence_residual[target_node].detach().cpu().item())
        if output.persistence_residual is not None
        else 0.0
    )
    evidence = np.zeros(store.node_count, dtype=np.float32)
    sources = output.evidence_edge_index[0].detach().cpu().numpy()
    local_targets = output.evidence_edge_index[1].detach().cpu().numpy()
    alpha = output.evidence_alpha.detach().cpu().numpy()
    mask = local_targets == target_node
    source_nodes = sources[mask] % store.node_count
    for node, weight in zip(source_nodes, alpha[mask, primary_concept], strict=False):
        evidence[int(node)] += float(weight)

    target_bin = start_bin + int(kwargs["timesteps"]) + int(kwargs["predict_ahead"])
    timestamp_values = np.asarray(store.data["bin_start_times"])
    if target_bin < timestamp_values.size:
        timestamp = str(timestamp_values[target_bin])[:16].replace("T", " ")
    else:
        timestamp = str(target_bin)
    conditional_mean = float(prediction[target_node])
    conditional_std = float(aleatoric[target_node])
    conditional_interval_low, conditional_interval_high, conditional_interval_method = predictive_count_interval(
        output.distribution,
        target_node=target_node,
        confidence=0.95,
    )
    mean = float(posterior_predictive["posterior_predictive_mean"])
    std = float(posterior_predictive["posterior_predictive_mc_std"])
    interval_low = float(
        posterior_predictive["posterior_predictive_interval_low_95"]
    )
    interval_high = float(
        posterior_predictive["posterior_predictive_interval_high_95"]
    )
    interval_method = str(
        posterior_predictive["posterior_predictive_interval_method"]
    )
    zero_prob = float(
        posterior_predictive["posterior_predictive_zero_probability"]
    )

    descriptors, sample_effects = collect_concept_effect_samples(
        store,
        model,
        test_indices,
        kwargs,
        concept_idx=primary_concept,
        max_windows=max(12, min(args.max_candidate_windows // 3, 40)),
    )
    case_label = args.case_label or ("New York" if store.city == "NewYork" else store.city)
    make_intelligibility_report(
        store=store,
        model=model,
        graph=graph,
        output=output,
        descriptors=descriptors,
        sample_effects=sample_effects,
        target=target,
        target_node=target_node,
        top_concepts=top_concepts,
        primary_concept=primary_concept,
        lag_residual=lag_residual,
        persistence_residual=persistence_residual,
        mean=mean,
        interval_low=interval_low,
        interval_high=interval_high,
        zero_prob=zero_prob,
        timestamp=timestamp,
        case_label=case_label,
        path=args.figure,
        link_ledger=link_ledger,
    )
    panel_paths = save_intelligibility_panels(
        store=store,
        graph=graph,
        output=output,
        descriptors=descriptors,
        sample_effects=sample_effects,
        target=target,
        target_node=target_node,
        top_concepts=top_concepts,
        primary_concept=primary_concept,
        lag_residual=lag_residual,
        persistence_residual=persistence_residual,
        mean=mean,
        interval_low=interval_low,
        interval_high=interval_high,
        zero_prob=zero_prob,
        timestamp=timestamp,
        case_label=case_label,
        panel_dir=args.panel_dir,
        panel_prefix=args.panel_prefix,
        link_ledger=link_ledger,
    )

    write_summary(
        args.summary_csv,
        {
            "city": store.city,
            "label": case_label,
            "time_bin_size": store.time_bin_size,
            "checkpoint": str(args.checkpoint),
            "graph_path": str(graph_path),
            "start_bin": start_bin,
            "target_bin": target_bin,
            "timestamp": timestamp,
            "target_node": target_node,
            "case_selection": case_selection,
            "observed": float(target[target_node]),
            "prediction": mean,
            "interval_low_95": interval_low,
            "interval_high_95": interval_high,
            "interval_method": interval_method,
            "posterior_predictive_std": std,
            "zero_probability": zero_prob,
            "conditional_prediction": conditional_mean,
            "conditional_interval_low_95": conditional_interval_low,
            "conditional_interval_high_95": conditional_interval_high,
            "conditional_interval_method": conditional_interval_method,
            "conditional_aleatoric_std": conditional_std,
            "conditional_zero_probability": float(
                output.distribution.log_prob(
                    torch.zeros_like(output.prediction)
                )[target_node]
                .exp()
                .cpu()
                .item()
            ),
            "lag_residual": lag_residual,
            "persistence_residual": persistence_residual,
            "primary_concept": primary_concept,
            "primary_concept_contribution": float(contributions[primary_concept]),
            "primary_concept_raw_head_output": float(
                raw_contributions[primary_concept]
            ),
            "primary_concept_evidence_mass": float(evidence.sum()),
            "figure": str(args.figure),
            "target_panel": str(panel_paths["target"]),
            "ledger_panel": str(panel_paths["ledger"]),
            "evidence_profile_panel": str(panel_paths["evidence_profile"]),
            "concept_source_matrix_panel": str(panel_paths["concept_source_matrix"]),
            "evidence_footprint_panel": str(panel_paths["footprint"]),
            "effect_trace_panel": str(panel_paths["effect_trace"]),
            **posterior_predictive,
            **(
                {
                    "bn_semantics_version": 2,
                    "link_bias": float(np.asarray(link_ledger["bias"])[0]),
                    "link_raw_bias": float(np.asarray(link_ledger["raw_bias"])[0]),
                    "link_concept_sum": float(np.asarray(link_ledger["concept"])[:, 0].sum()),
                    "link_other_concepts": float(
                        np.asarray(link_ledger["concept"])[:, 0].sum()
                        - np.asarray(link_ledger["concept"])[top_concepts[:6], 0].sum()
                    ),
                    "link_lag": float(np.asarray(link_ledger["lag"])[0]),
                    "link_persistence": float(np.asarray(link_ledger["persistence"])[0]),
                    "link_final": float(np.asarray(link_ledger["final"])[0]),
                    "link_reconstructed": float(np.asarray(link_ledger["reconstructed"])[0]),
                    "link_bias_all": json.dumps(
                        np.asarray(link_ledger["bias"]).tolist(), separators=(",", ":")
                    ),
                    "link_concept_sum_all": json.dumps(
                        np.asarray(link_ledger["concept"]).sum(axis=0).tolist(),
                        separators=(",", ":"),
                    ),
                    "link_lag_all": json.dumps(
                        np.asarray(link_ledger["lag"]).tolist(), separators=(",", ":")
                    ),
                    "link_persistence_all": json.dumps(
                        np.asarray(link_ledger["persistence"]).tolist(),
                        separators=(",", ":"),
                    ),
                    "link_final_all": json.dumps(
                        np.asarray(link_ledger["final"]).tolist(), separators=(",", ":")
                    ),
                    "link_closure_max_abs": link_ledger["closure_max_abs"],
                    "persistence_mean_effect": link_ledger["persistence_mean_effect"],
                    "persistence_mean_fraction": link_ledger["persistence_mean_fraction"],
                }
                if link_ledger is not None
                else {}
            ),
        },
    )
    print(f"Wrote {args.figure}")
    for panel_path in panel_paths.values():
        print(f"Wrote {panel_path}")
    print(f"Wrote {args.summary_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
