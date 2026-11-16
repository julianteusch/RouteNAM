#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import sys
import time
from collections import OrderedDict
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from routenam.scoring import MetricAccumulator, predictive_distribution_crps  # noqa: E402
from routenam.data import TemporalODGraphStore, concat_spatiotemporal_graph_batches  # noqa: E402
from routenam.models.st_graphbeam import STGraphBEAM  # noqa: E402
from routenam.models.st_graphbeam_bn import STGraphBEAMBN  # noqa: E402
from routenam.graph_paths import find_temporal_od_graph_artifact  # noqa: E402


LOSS_CHOICES = ("nll", "mse", "log1p_mse", "hybrid_mse", "hybrid_log1p_mse")
LOWER_IS_BETTER = {
    "mse",
    "mae",
    "smape",
    "mre",
    "nll",
    "predictive_nll",
    "gaussian_nll",
    "elbo_nll",
    "zero_rate_error",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train OD-GraphBEAM on sparse time-local OD graph artifacts."
    )
    parser.add_argument("--graph_path", type=Path, default=None)
    parser.add_argument(
        "--data_dir", type=Path, default=PROJECT_ROOT / "data" / "public_mobility" / "temporal_od_graphs"
    )
    parser.add_argument("--city", default=None)
    parser.add_argument("--grid_cell_size", type=int, default=1000)
    parser.add_argument("--time_bin_size", type=float, default=6.0)
    parser.add_argument("--timesteps", type=int, default=4)
    parser.add_argument("--predict_ahead", type=int, default=0)
    parser.add_argument(
        "--include_od_edges", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--temporal_lags", type=int, default=1)
    parser.add_argument(
        "--include_temporal_reverse_edges",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--edge_weight_transform", choices=["log1p", "linear"], default="log1p"
    )
    parser.add_argument(
        "--node_count_transform", choices=["log1p", "linear"], default="log1p"
    )
    parser.add_argument(
        "--include_od_node_features",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--od_node_feature_transform", choices=["log1p", "linear"], default="log1p"
    )
    parser.add_argument(
        "--include_node_context_features",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--node_context_feature_transform", choices=["log1p", "linear"], default="log1p"
    )
    parser.add_argument(
        "--include_graph_level_features",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--graph_level_feature_transform", choices=["log1p", "linear"], default="log1p"
    )
    parser.add_argument("--target_lag_feature_count", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--learning_rate", type=float, default=5e-4)
    parser.add_argument("--min_learning_rate", type=float, default=0.0)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--adam_beta2", type=float, default=0.999)
    parser.add_argument("--adam_eps", type=float, default=1e-8)
    parser.add_argument("--hidden_channels", type=int, default=64)
    parser.add_argument("--gnn_layers", type=int, default=2)
    parser.add_argument("--num_concepts", type=int, default=16)
    parser.add_argument(
        "--model_variant", choices=["graphbeam", "bn"], default="graphbeam"
    )
    parser.add_argument("--effect_hidden_channels", type=int, default=16)
    parser.add_argument("--effect_layers", type=int, default=2)
    parser.add_argument("--lag_residual_features", type=int, default=4)
    parser.add_argument("--lag_residual_hidden_channels", type=int, default=16)
    parser.add_argument(
        "--persistence_residual", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--aggregation_mode", choices=["mean", "dual"], default="dual")
    parser.add_argument("--evidence_pooling", choices=["softmax"], default="softmax")
    parser.add_argument(
        "--distribution",
        choices=["negative_binomial", "poisson", "zinb"],
        default="zinb",
    )
    parser.add_argument("--kl_weight", type=float, default=1e-6)
    parser.add_argument("--prior_std", type=float, default=1.0)
    parser.add_argument("--latent_kl_weight", type=float, default=1e-3)
    parser.add_argument("--concept_kl_weight", type=float, default=None)
    parser.add_argument("--edge_kl_weight", type=float, default=None)
    parser.add_argument("--concept_prior_std", type=float, default=1.0)
    parser.add_argument(
        "--edge_prior", choices=["uniform", "edge_weight"], default="edge_weight"
    )
    parser.add_argument("--parent_temperature", type=float, default=1.0)
    parser.add_argument(
        "--sample_parents", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument("--concept_free_bits", type=float, default=0.0)
    parser.add_argument("--edge_free_bits", type=float, default=0.0)
    parser.add_argument(
        "--bn_curriculum", choices=["none", "teacher_free"], default="none"
    )
    parser.add_argument("--bn_deterministic_epochs", type=int, default=0)
    parser.add_argument("--bn_anneal_epochs", type=int, default=0)
    parser.add_argument("--bn_kl_start_fraction", type=float, default=1.0)
    parser.add_argument("--bn_parameter_kl_start_fraction", type=float, default=1.0)
    parser.add_argument("--nb_total_count_bias_init", type=float, default=None)
    parser.add_argument("--zinb_zero_logit_bias_init", type=float, default=None)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--loss", choices=LOSS_CHOICES, default="nll")
    parser.add_argument("--hybrid_loss_weight", type=float, default=0.10)
    parser.add_argument(
        "--training_protocol", choices=["single", "staged"], default="staged"
    )
    parser.add_argument("--mean_stage_epochs", type=int, default=8)
    parser.add_argument(
        "--mean_stage_loss", choices=["mse", "log1p_mse"], default="log1p_mse"
    )
    parser.add_argument("--calibration_stage_epochs", type=int, default=4)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--window_batch_size", type=int, default=1)
    parser.add_argument("--eval_window_batch_size", type=int, default=0)
    parser.add_argument("--window_cache_size", type=int, default=0)
    parser.add_argument(
        "--lr_scheduler", choices=["none", "cosine", "plateau"], default="plateau"
    )
    parser.add_argument("--warmup_epochs", type=int, default=0)
    parser.add_argument("--plateau_factor", type=float, default=0.5)
    parser.add_argument("--plateau_patience", type=int, default=4)
    parser.add_argument(
        "--early_stop_metric", choices=sorted(LOWER_IS_BETTER), default="mse"
    )
    parser.add_argument("--eval_split", choices=["valid", "test"], default="test")
    parser.add_argument("--train_fraction", type=float, default=0.70)
    parser.add_argument("--valid_fraction", type=float, default=0.15)
    parser.add_argument("--split_gap_windows", type=int, default=0)
    parser.add_argument("--max_train_windows_per_epoch", type=int, default=0)
    parser.add_argument("--max_eval_windows", type=int, default=0)
    parser.add_argument("--crps_samples", type=int, default=64)
    parser.add_argument("--posterior_predictive_samples", type=int, default=0)
    parser.add_argument("--mc_uncertainty_samples", type=int, default=0)
    parser.add_argument("--eval_every", type=int, default=1)
    parser.add_argument("--log_every", type=int, default=100)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--results_csv",
        type=Path,
        default=PROJECT_ROOT / "results" / "od_graphbeam_runs.csv",
    )
    parser.add_argument("--checkpoint_path", type=Path, default=None)
    return parser.parse_args()


def graph_path_from_args(args: argparse.Namespace) -> Path:
    if args.graph_path is not None:
        return args.graph_path
    if args.city is None:
        raise ValueError("Pass --graph_path or --city to select a temporal OD graph artifact")
    return find_temporal_od_graph_artifact(
        args.data_dir,
        args.city,
        args.grid_cell_size,
        args.time_bin_size,
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def split_windows(
    store: TemporalODGraphStore, args: argparse.Namespace
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_windows = store.bins - int(args.timesteps) - int(args.predict_ahead)
    if n_windows < 10:
        raise ValueError(f"Too few OD windows: {n_windows}")
    indices = np.arange(n_windows, dtype=np.int32)
    train_end = max(1, int(np.floor(n_windows * float(args.train_fraction))))
    valid_size = max(1, int(np.floor(n_windows * float(args.valid_fraction))))
    gap = max(0, int(args.split_gap_windows))
    valid_start = min(n_windows, train_end + gap)
    valid_end = min(n_windows, valid_start + valid_size)
    test_start = min(n_windows, valid_end + gap)
    train = indices[:train_end]
    valid = indices[valid_start:valid_end]
    test = indices[test_start:]
    if train.size == 0 or valid.size == 0 or test.size == 0:
        raise ValueError(
            f"Invalid split sizes train={train.size} valid={valid.size} test={test.size}; "
            "adjust train_fraction/valid_fraction/split_gap_windows"
        )
    return train, valid, test


def select_train_windows(
    indices: np.ndarray, *, max_windows: int, rng: np.random.Generator
) -> np.ndarray:
    if max_windows > 0 and indices.size > max_windows:
        selected = rng.choice(indices, size=max_windows, replace=False)
    else:
        selected = indices.copy()
    rng.shuffle(selected)
    return selected


def select_eval_windows(indices: np.ndarray, *, max_windows: int) -> np.ndarray:
    if max_windows <= 0 or indices.size <= max_windows:
        return indices
    positions = np.linspace(0, indices.size - 1, num=max_windows, dtype=np.int64)
    return indices[positions]


def graph_kwargs(args: argparse.Namespace, device: torch.device) -> dict[str, object]:
    target_lag_feature_count = max(
        int(args.target_lag_feature_count),
        int(args.lag_residual_features),
        1 if bool(args.persistence_residual) else 0,
    )
    return {
        "timesteps": int(args.timesteps),
        "predict_ahead": int(args.predict_ahead),
        "target_lag_feature_count": target_lag_feature_count,
        "include_od_edges": bool(getattr(args, "include_od_edges", True)),
        "temporal_lags": int(args.temporal_lags),
        "include_temporal_reverse_edges": bool(args.include_temporal_reverse_edges),
        "edge_weight_transform": args.edge_weight_transform,
        "node_count_transform": args.node_count_transform,
        "include_od_node_features": bool(args.include_od_node_features),
        "od_node_feature_transform": args.od_node_feature_transform,
        "include_node_context_features": bool(args.include_node_context_features),
        "node_context_feature_transform": args.node_context_feature_transform,
        "include_graph_level_features": bool(args.include_graph_level_features),
        "graph_level_feature_transform": args.graph_level_feature_transform,
        "device": device,
    }


def compute_training_loss(
    model: STGraphBEAM,
    graph,
    *,
    loss_name: str,
    hybrid_loss_weight: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    if loss_name not in LOSS_CHOICES:
        raise ValueError(
            f"Unsupported loss {loss_name!r}; expected one of {LOSS_CHOICES}"
        )
    output = model(graph)
    target = graph.target.reshape(output.prediction.shape).to(
        device=output.prediction.device,
        dtype=output.prediction.dtype,
    )
    predictive_nll = -output.distribution.log_prob(target).mean()
    nll = predictive_nll + output.kl
    mse = nn.functional.mse_loss(output.prediction, target)
    log1p_mse = nn.functional.mse_loss(
        torch.log1p(output.prediction.clamp_min(0.0)),
        torch.log1p(target.clamp_min(0.0)),
    )
    if loss_name == "mse":
        loss = mse + output.kl
    elif loss_name == "log1p_mse":
        loss = log1p_mse + output.kl
    elif loss_name == "hybrid_mse":
        loss = nll + float(hybrid_loss_weight) * mse
    elif loss_name == "hybrid_log1p_mse":
        loss = nll + float(hybrid_loss_weight) * log1p_mse
    else:
        loss = nll
    return loss, {
        "loss": loss.detach(),
        "predictive_nll": predictive_nll.detach(),
        "nll": nll.detach(),
        "mse": mse.detach(),
        "log1p_mse": log1p_mse.detach(),
    }


def _batched_window_indices(indices: np.ndarray, batch_size: int):
    batch_size = max(1, int(batch_size))
    for start in range(0, int(indices.size), batch_size):
        yield indices[start : start + batch_size]


def _window_cache_key(start_bin: int, kwargs: dict[str, object]) -> tuple[object, ...]:
    parts = []
    for key, value in sorted(kwargs.items()):
        parts.append((key, str(value) if key == "device" else value))
    return (int(start_bin), *parts)


def _build_window_cached(
    store: TemporalODGraphStore,
    start_bin: int,
    kwargs: dict[str, object],
    window_cache: OrderedDict[tuple[object, ...], object] | None,
    max_cache_size: int,
):
    if window_cache is None or max_cache_size <= 0:
        return store.build_window(start_bin=int(start_bin), **kwargs)
    key = _window_cache_key(int(start_bin), kwargs)
    graph = window_cache.get(key)
    if graph is not None:
        window_cache.move_to_end(key)
        return graph
    graph = store.build_window(start_bin=int(start_bin), **kwargs)
    window_cache[key] = graph
    while len(window_cache) > max_cache_size:
        window_cache.popitem(last=False)
    return graph


def build_window_batch(
    store: TemporalODGraphStore,
    start_bins: np.ndarray,
    kwargs: dict[str, object],
    *,
    window_cache: OrderedDict[tuple[object, ...], object] | None = None,
    max_cache_size: int = 0,
):
    graphs = [
        _build_window_cached(
            store, int(start_bin), kwargs, window_cache, int(max_cache_size)
        )
        for start_bin in start_bins
    ]
    if len(graphs) == 1:
        return graphs[0]
    return concat_spatiotemporal_graph_batches(graphs)


def scheduled_loss_name(args: argparse.Namespace, epoch: int) -> str:
    if args.training_protocol == "single":
        return str(args.loss)
    if epoch < max(0, int(args.mean_stage_epochs)):
        return str(args.mean_stage_loss)
    calibration_epochs = max(0, int(args.calibration_stage_epochs))
    if calibration_epochs > 0 and epoch >= max(
        0, int(args.epochs) - calibration_epochs
    ):
        return "nll"
    return str(args.loss)


def estimate_target_distribution_stats(
    store: TemporalODGraphStore,
    train_indices: np.ndarray,
    args: argparse.Namespace,
) -> tuple[float, float]:
    target_bins = (
        train_indices.astype(np.int64) + int(args.timesteps) + int(args.predict_ahead)
    )
    values = (
        store.data["pickup_counts"][target_bins]
        .astype(np.float64, copy=False)
        .reshape(-1)
    )
    sigma = max(float(values.std()), 1e-6)
    mean = float(values.mean()) if values.size else 0.0
    var = float(values.var()) if values.size else 0.0
    alpha = (
        0.0 if mean <= 1e-12 or var <= mean else max((var - mean) / (mean * mean), 0.0)
    )
    return sigma, alpha


def train_epoch(
    model: STGraphBEAM,
    store: TemporalODGraphStore,
    indices: np.ndarray,
    optimizer: torch.optim.Optimizer,
    args: argparse.Namespace,
    kwargs: dict[str, object],
    *,
    loss_name: str | None = None,
    window_cache: OrderedDict[tuple[object, ...], object] | None = None,
) -> float:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    grad_steps = max(1, int(args.gradient_accumulation_steps))
    window_batch_size = max(1, int(getattr(args, "window_batch_size", 1)))
    max_cache_size = max(0, int(getattr(args, "window_cache_size", 0)))
    chunks_per_step = max(1, math.ceil(grad_steps / window_batch_size))
    active_loss = str(loss_name or args.loss)
    for step, start_bins in enumerate(
        _batched_window_indices(indices, window_batch_size), start=1
    ):
        graph = build_window_batch(
            store,
            start_bins,
            kwargs,
            window_cache=window_cache,
            max_cache_size=max_cache_size,
        )
        loss, _components = compute_training_loss(
            model,
            graph,
            loss_name=active_loss,
            hybrid_loss_weight=args.hybrid_loss_weight,
        )
        (loss / chunks_per_step).backward()
        seen_windows = min(step * window_batch_size, int(indices.size))
        total += float(loss.detach().item()) * int(start_bins.size)
        is_last_step = seen_windows >= int(indices.size)
        if step % chunks_per_step == 0 or is_last_step:
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), float(args.grad_clip)
                )
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        if args.log_every > 0 and seen_windows % int(args.log_every) == 0:
            print(
                f"  train window {seen_windows}/{indices.size}; loss={total / seen_windows:.4f}",
                flush=True,
            )
    return total / max(int(indices.size), 1)


@torch.no_grad()
def evaluate(
    model: STGraphBEAM,
    store: TemporalODGraphStore,
    indices: np.ndarray,
    args: argparse.Namespace,
    kwargs: dict[str, object],
    *,
    gaussian_sigma: float,
    nb_alpha: float,
    window_cache: OrderedDict[tuple[object, ...], object] | None = None,
    posterior_predictive_samples: int = 0,
    posterior_predictive_seed: int | None = None,
) -> dict[str, float]:
    model.eval()
    pp_sample_count = int(posterior_predictive_samples)
    if pp_sample_count == 1 or pp_sample_count < 0:
        raise ValueError("posterior_predictive_samples must be 0 or at least 2")
    if pp_sample_count > 0 and not isinstance(model, STGraphBEAMBN):
        raise ValueError("posterior-predictive evaluation is available only for BN")
    accumulator = MetricAccumulator(nb_alpha=nb_alpha, gaussian_sigma=gaussian_sigma)
    predictive_nll_sum = 0.0
    predictive_crps_sum = 0.0
    target_count = 0
    elbo_window_sum = 0.0
    zero_prob_sum = 0.0
    observed_zero_count = 0
    bn_sums: dict[str, float] = {}
    bn_windows = 0
    posterior_predictive_nll_sum = 0.0
    posterior_predictive_crps_sum = 0.0
    posterior_predictive_batch = 0
    eval_window_batch_size = int(getattr(args, "eval_window_batch_size", 0))
    if eval_window_batch_size <= 0:
        eval_window_batch_size = int(getattr(args, "window_batch_size", 1))
    max_cache_size = max(0, int(getattr(args, "window_cache_size", 0)))
    for start_bins in _batched_window_indices(indices, eval_window_batch_size):
        graph = build_window_batch(
            store,
            start_bins,
            kwargs,
            window_cache=window_cache,
            max_cache_size=max_cache_size,
        )
        output = model(graph)
        target = graph.target.reshape(output.prediction.shape).to(
            device=output.prediction.device,
            dtype=output.prediction.dtype,
        )
        log_prob = output.distribution.log_prob(target)
        predictive_nll_sum += float((-log_prob).sum().item())
        crps = predictive_distribution_crps(
            output.distribution,
            target,
            sample_count=int(getattr(args, "crps_samples", 64)),
        )
        predictive_crps_sum += float(crps.sum().item())
        target_count += int(target.numel())
        elbo_window_sum += float((-log_prob).mean().item() + output.kl.item()) * int(
            start_bins.size
        )
        zero_prob = output.distribution.log_prob(torch.zeros_like(target)).exp()
        zero_prob_sum += float(zero_prob.sum().item())
        observed_zero_count += int((target <= 0).sum().item())
        accumulator.update(output.prediction.detach().cpu(), target.detach().cpu())
        if pp_sample_count > 0:
            pp_metrics = model.posterior_predictive_metrics(
                graph,
                target,
                sample_count=pp_sample_count,
                seed=(
                    None
                    if posterior_predictive_seed is None
                    else int(posterior_predictive_seed) + posterior_predictive_batch
                ),
            )
            posterior_predictive_nll_sum += float(
                pp_metrics["posterior_predictive_nll"].sum().item()
            )
            posterior_predictive_crps_sum += float(
                pp_metrics["posterior_predictive_crps"].sum().item()
            )
            posterior_predictive_batch += 1
        if update_bn_diagnostics(model, output, graph, args, bn_sums):
            bn_windows += int(start_bins.size)
    point = accumulator.compute().as_dict()
    predictive_nll = predictive_nll_sum / max(target_count, 1)
    predictive_crps = predictive_crps_sum / max(target_count, 1)
    point["predictive_nll"] = predictive_nll
    point["conditional_nll"] = predictive_nll
    point["elbo_nll"] = elbo_window_sum / max(int(indices.size), 1)
    point["nll"] = predictive_nll
    point["predictive_crps"] = predictive_crps
    point["conditional_crps"] = predictive_crps
    point["crps"] = predictive_crps
    if pp_sample_count > 0:
        point["posterior_predictive_nll"] = posterior_predictive_nll_sum / max(
            target_count, 1
        )
        point["posterior_predictive_crps"] = posterior_predictive_crps_sum / max(
            target_count, 1
        )
        point["nll"] = point["posterior_predictive_nll"]
        point["crps"] = point["posterior_predictive_crps"]
    point["observed_zero_rate"] = observed_zero_count / max(target_count, 1)
    point["predicted_zero_probability"] = zero_prob_sum / max(target_count, 1)
    point["zero_rate_error"] = abs(
        point["predicted_zero_probability"] - point["observed_zero_rate"]
    )
    if bn_windows:
        for key, value in bn_sums.items():
            point[key] = value / bn_windows
    return point


def update_bn_diagnostics(
    model: torch.nn.Module,
    output,
    graph,
    args: argparse.Namespace,
    sums: dict[str, float],
) -> bool:
    updated = False
    window_count = (
        int(graph.batch.max().item()) + 1
        if getattr(graph, "batch", None) is not None and graph.batch.numel() > 0
        else 1
    )

    def add(name: str, tensor: torch.Tensor | None) -> None:
        nonlocal updated
        if tensor is None:
            return
        sums[name] = sums.get(name, 0.0) + float(
            tensor.detach().to(torch.float32).mean().item()
        ) * window_count
        updated = True

    add("bn_parent_entropy", getattr(output, "parent_entropy", None))
    add("bn_parent_effective_count", getattr(output, "parent_effective_count", None))
    add("bn_parent_max_probability", getattr(output, "parent_max_probability", None))
    add("bn_concept_posterior_scale", getattr(output, "concept_posterior_scale", None))
    add("bn_concept_kl", getattr(output, "concept_kl", None))
    add("bn_edge_kl", getattr(output, "edge_kl", None))
    add("bn_concept_kl_penalized", getattr(output, "concept_kl_penalized", None))
    add("bn_edge_kl_penalized", getattr(output, "edge_kl_penalized", None))

    edge_type_prob = getattr(output, "parent_edge_type_probability", None)
    if edge_type_prob is not None:
        max_edge_type = edge_type_prob.detach().to(torch.float32).amax(dim=-1).mean()
        sums["bn_parent_edge_type_max_probability"] = sums.get(
            "bn_parent_edge_type_max_probability", 0.0
        ) + float(max_edge_type.item()) * window_count
        updated = True

    sample_count = int(getattr(args, "mc_uncertainty_samples", 0))
    if sample_count > 0 and hasattr(model, "posterior_predictive_components"):
        components = model.posterior_predictive_components(
            graph, sample_count=sample_count
        )
        for name, tensor in components.items():
            sums[f"bn_mc_{name}"] = sums.get(f"bn_mc_{name}", 0.0) + float(
                tensor.detach().to(torch.float32).mean().item()
            ) * window_count
        updated = True
    return updated


def set_cosine_lr(
    optimizer: torch.optim.Optimizer, args: argparse.Namespace, epoch: int
) -> float:
    if args.lr_scheduler != "cosine":
        return float(optimizer.param_groups[0]["lr"])
    if args.warmup_epochs > 0 and epoch < args.warmup_epochs:
        lr = args.learning_rate * float(epoch + 1) / float(args.warmup_epochs)
    else:
        decay_epochs = max(args.epochs - args.warmup_epochs - 1, 1)
        progress = min(max(epoch - args.warmup_epochs, 0) / decay_epochs, 1.0)
        lr = args.min_learning_rate + 0.5 * (
            args.learning_rate - args.min_learning_rate
        ) * (1.0 + math.cos(math.pi * progress))
    for group in optimizer.param_groups:
        group["lr"] = lr
    return float(lr)


def _clamped_fraction(value: object, *, default: float) -> float:
    try:
        fraction = float(value)
    except (TypeError, ValueError):
        fraction = float(default)
    return min(max(fraction, 0.0), 1.0)


def bn_curriculum_factor(
    args: argparse.Namespace,
    epoch: int,
    *,
    parameter_kl: bool = False,
    final: bool = False,
) -> float:
    """Return the KL multiplier for a teacher-free BN curriculum epoch."""

    if final or str(getattr(args, "bn_curriculum", "none")) == "none":
        return 1.0
    start_attr = (
        "bn_parameter_kl_start_fraction" if parameter_kl else "bn_kl_start_fraction"
    )
    start = _clamped_fraction(getattr(args, start_attr, 1.0), default=1.0)
    deterministic_epochs = max(0, int(getattr(args, "bn_deterministic_epochs", 0)))
    anneal_epochs = max(0, int(getattr(args, "bn_anneal_epochs", 0)))
    if int(epoch) < deterministic_epochs:
        return start
    if anneal_epochs <= 0:
        return 1.0
    progress = min(
        max((int(epoch) - deterministic_epochs + 1) / float(anneal_epochs), 0.0), 1.0
    )
    smooth = 0.5 - 0.5 * math.cos(math.pi * progress)
    return start + (1.0 - start) * smooth


def apply_bn_curriculum(
    model: torch.nn.Module, args: argparse.Namespace, epoch: int, *, final: bool = False
) -> None:
    """Apply teacher-free BN curriculum attributes for the next train/eval pass."""

    if not hasattr(model, "latent_kl_weight"):
        return
    latent_factor = bn_curriculum_factor(args, epoch, final=final)
    parameter_factor = bn_curriculum_factor(args, epoch, parameter_kl=True, final=final)
    latent_weight = float(
        getattr(args, "latent_kl_weight", getattr(model, "latent_kl_weight", 0.0))
    )
    concept_arg = getattr(args, "concept_kl_weight", None)
    edge_arg = getattr(args, "edge_kl_weight", None)
    concept_weight = latent_weight if concept_arg is None else float(concept_arg)
    edge_weight = latent_weight if edge_arg is None else float(edge_arg)
    model.latent_kl_weight = latent_weight * latent_factor
    model.concept_kl_weight = concept_weight * latent_factor
    model.edge_kl_weight = edge_weight * latent_factor
    if hasattr(model, "kl_weight"):
        model.kl_weight = (
            float(getattr(args, "kl_weight", getattr(model, "kl_weight", 0.0)))
            * parameter_factor
        )
    if hasattr(model, "concept_free_bits"):
        model.concept_free_bits = max(
            0.0, float(getattr(args, "concept_free_bits", 0.0))
        )
    if hasattr(model, "edge_free_bits"):
        model.edge_free_bits = max(0.0, float(getattr(args, "edge_free_bits", 0.0)))

    deterministic_epochs = max(0, int(getattr(args, "bn_deterministic_epochs", 0)))
    deterministic = (
        str(getattr(args, "bn_curriculum", "none")) != "none"
        and not final
        and int(epoch) < deterministic_epochs
    )
    model.deterministic_latents = bool(deterministic)
    model.sample_parents = bool(getattr(args, "sample_parents", False)) and not bool(
        deterministic
    )


def bn_runtime_fields(model: torch.nn.Module) -> dict[str, float | bool]:
    if not hasattr(model, "latent_kl_weight"):
        return {}
    return {
        "effective_kl_weight": float(getattr(model, "kl_weight", 0.0)),
        "effective_latent_kl_weight": float(getattr(model, "latent_kl_weight", 0.0)),
        "effective_concept_kl_weight": float(getattr(model, "concept_kl_weight", 0.0)),
        "effective_edge_kl_weight": float(getattr(model, "edge_kl_weight", 0.0)),
        "effective_concept_free_bits": float(getattr(model, "concept_free_bits", 0.0)),
        "effective_edge_free_bits": float(getattr(model, "edge_free_bits", 0.0)),
        "effective_sample_parents": bool(getattr(model, "sample_parents", False)),
        "effective_deterministic_latents": bool(
            getattr(model, "deterministic_latents", False)
        ),
    }


@torch.no_grad()
def initialize_distribution_biases(
    model: torch.nn.Module, args: argparse.Namespace
) -> None:
    """Optional OD-count likelihood initialization for NB/ZINB heads."""

    bias = getattr(model, "bias", None)
    if bias is None:
        return
    distribution_name = str(
        getattr(model, "distribution_name", getattr(args, "distribution", ""))
    )
    total_count_bias = getattr(args, "nb_total_count_bias_init", None)
    if (
        distribution_name in {"negative_binomial", "zinb"}
        and total_count_bias is not None
        and bias.numel() >= 2
    ):
        bias[1].fill_(float(total_count_bias))
    zero_logit_bias = getattr(args, "zinb_zero_logit_bias_init", None)
    if (
        distribution_name == "zinb"
        and zero_logit_bias is not None
        and bias.numel() >= 3
    ):
        bias[2].fill_(float(zero_logit_bias))


def append_result(path: Path, row: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(row.keys())
    rows: list[dict[str, str]] = []
    if path.exists():
        with path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            existing_fields = list(reader.fieldnames or [])
            rows = list(reader)
        fieldnames = existing_fields + [
            key for key in fieldnames if key not in existing_fields
        ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
        writer.writerow(row)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bn_v2_artifact_metadata(
    model: torch.nn.Module,
    args: argparse.Namespace,
    graph_path: Path,
) -> dict[str, object]:
    bn_variant = str(getattr(args, "model_variant", "")).lower() == "bn"
    bn_model = isinstance(model, STGraphBEAMBN)
    if bn_variant != bn_model:
        raise RuntimeError(
            "model_variant and instantiated model disagree about BN-v2 semantics"
        )
    if not bn_variant:
        return {}
    semantics_version = int(model.SEMANTICS_VERSION)
    if semantics_version != 2:
        raise RuntimeError(
            f"BN-v2 artifact writer requires semantics version 2, got {semantics_version}"
        )
    resolved_graph = graph_path.resolve()
    normalized_args = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    normalized_args["graph_path"] = str(resolved_graph)
    config_payload = json.dumps(
        normalized_args,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    posterior_predictive_samples = int(
        getattr(args, "posterior_predictive_samples", 0)
    )
    if posterior_predictive_samples < 2:
        raise ValueError(
            "BN-v2 artifacts require at least two posterior-predictive samples"
        )
    return {
        "artifact_schema": "st_graphbeam_bn_v2",
        "bn_semantics_version": semantics_version,
        "model_variant": "bn",
        "model_class": type(model).__name__,
        "seed": int(args.seed),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "graph_path": str(resolved_graph),
        "graph_sha256": sha256_file(resolved_graph),
        "config_sha256": hashlib.sha256(config_payload).hexdigest(),
        "parent_gradient_estimator": (
            "hard_st_gumbel" if bool(args.sample_parents) else "hard_st_categorical"
        ),
        "parent_temperature_active": True,
        "parent_temperature_role": "categorical_posterior",
        "gumbel_relaxation_temperature": 1.0,
        "nll_estimator": "posterior_predictive_shared_mc_logmeanexp",
        "crps_estimator": "posterior_predictive_shared_mc_u_statistic",
        "conditional_nll_field": "conditional_nll",
        "conditional_crps_field": "conditional_crps",
        "validation_nll_estimator": "deterministic_latent_mean_conditional",
        "early_stop_score_field": (
            "conditional_nll"
            if str(getattr(args, "early_stop_metric", "nll")) == "nll"
            else str(getattr(args, "early_stop_metric", "nll"))
        ),
        "posterior_predictive_estimator": "shared_mc_logmeanexp_u_statistic",
        "marginal_nll_field": "nll",
        "marginal_crps_field": "crps",
        "posterior_predictive_nll_alias": "posterior_predictive_nll",
        "posterior_predictive_crps_alias": "posterior_predictive_crps",
        "total_variance_estimator": (
            "mc_expected_conditional_plus_unbiased_joint_conditional_mean_variance"
        ),
        "posterior_predictive_samples": posterior_predictive_samples,
    }


def build_model(args: argparse.Namespace, sample_graph) -> torch.nn.Module:
    common = {
        "in_features": sample_graph.node_features.size(1),
        "num_concepts": int(args.num_concepts),
        "hidden_channels": int(args.hidden_channels),
        "gnn_layers": int(args.gnn_layers),
        "num_edge_types": int(sample_graph.num_edge_types),
        "distribution": args.distribution,
        "prior_std": float(args.prior_std),
        "kl_weight": float(args.kl_weight),
        "dropout": float(args.dropout),
        "effect_hidden_channels": int(args.effect_hidden_channels),
        "effect_layers": int(args.effect_layers),
        "lag_residual_features": int(args.lag_residual_features),
        "lag_residual_hidden_channels": int(args.lag_residual_hidden_channels),
        "persistence_residual": bool(args.persistence_residual),
        "aggregation_mode": args.aggregation_mode,
        "evidence_pooling": args.evidence_pooling,
    }
    if args.model_variant == "bn":
        model = STGraphBEAMBN(
            **common,
            latent_kl_weight=float(args.latent_kl_weight),
            concept_kl_weight=None
            if args.concept_kl_weight is None
            else float(args.concept_kl_weight),
            edge_kl_weight=None
            if args.edge_kl_weight is None
            else float(args.edge_kl_weight),
            concept_prior_std=float(args.concept_prior_std),
            edge_prior=str(args.edge_prior),
            parent_temperature=float(args.parent_temperature),
            sample_parents=bool(args.sample_parents),
            concept_free_bits=float(getattr(args, "concept_free_bits", 0.0)),
            edge_free_bits=float(getattr(args, "edge_free_bits", 0.0)),
        )
    else:
        model = STGraphBEAM(**common)
    initialize_distribution_biases(model, args)
    return model


def main() -> int:
    args = parse_args()
    posterior_predictive_samples = int(args.posterior_predictive_samples)
    if posterior_predictive_samples == 1 or posterior_predictive_samples < 0:
        raise ValueError("posterior_predictive_samples must be 0 or at least 2")
    if args.model_variant == "bn" and posterior_predictive_samples < 2:
        raise ValueError(
            "BN-v2 runs require at least two posterior-predictive samples"
        )
    if posterior_predictive_samples > 0 and args.model_variant != "bn":
        raise ValueError("posterior_predictive_samples is available only for BN")
    set_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device_name = (
        args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"
    )
    device = torch.device(device_name)
    graph_path = graph_path_from_args(args)
    if not graph_path.exists():
        raise FileNotFoundError(f"Missing OD graph artifact: {graph_path}")

    store = TemporalODGraphStore(graph_path)
    train_indices, valid_indices, test_indices = split_windows(store, args)
    eval_valid_indices = select_eval_windows(
        valid_indices, max_windows=int(args.max_eval_windows)
    )
    eval_test_indices = select_eval_windows(
        test_indices, max_windows=int(args.max_eval_windows)
    )
    gaussian_sigma, nb_alpha = estimate_target_distribution_stats(
        store, train_indices, args
    )
    kwargs = graph_kwargs(args, device)
    rng = np.random.default_rng(args.seed)
    window_cache = (
        OrderedDict() if int(getattr(args, "window_cache_size", 0)) > 0 else None
    )

    sample_graph = store.build_window(start_bin=int(train_indices[0]), **kwargs)
    model = build_model(args, sample_graph).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        betas=(0.9, args.adam_beta2),
        eps=args.adam_eps,
    )
    plateau_scheduler = None
    if args.lr_scheduler == "plateau":
        plateau_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=args.plateau_factor,
            patience=args.plateau_patience,
        )

    print(
        f"OD-GraphBEAM {store.city} gcs={store.grid_cell_size} tbs={store.time_bin_size:g}; "
        f"nodes={store.node_count}; windows train/valid/test="
        f"{train_indices.size}/{valid_indices.size}/{test_indices.size}; device={device}",
        flush=True,
    )
    print(
        f"Target train sigma={gaussian_sigma:.4f}; nb_alpha={nb_alpha:.6f}", flush=True
    )

    best_state = deepcopy(model.state_dict())
    best_metrics = {args.early_stop_metric: float("inf")}
    best_epoch = -1
    patience_count = 0
    started = time.monotonic()

    for epoch in range(int(args.epochs)):
        apply_bn_curriculum(model, args, epoch, final=False)
        lr = set_cosine_lr(optimizer, args, epoch)
        train_order = select_train_windows(
            train_indices,
            max_windows=int(args.max_train_windows_per_epoch),
            rng=rng,
        )
        active_loss = scheduled_loss_name(args, epoch)
        train_loss = train_epoch(
            model,
            store,
            train_order,
            optimizer,
            args,
            kwargs,
            loss_name=active_loss,
            window_cache=window_cache,
        )
        should_eval = (epoch + 1) % max(1, int(args.eval_every)) == 0 or epoch == 0
        if not should_eval:
            print(
                f"Epoch {epoch:03d}; lr={lr:.6g}; loss={active_loss}; train_loss={train_loss:.4f}",
                flush=True,
            )
            continue
        metrics = evaluate(
            model,
            store,
            eval_valid_indices,
            args,
            kwargs,
            gaussian_sigma=gaussian_sigma,
            nb_alpha=nb_alpha,
            window_cache=window_cache,
        )
        if plateau_scheduler is not None:
            plateau_scheduler.step(metrics[args.early_stop_metric])
            lr = float(optimizer.param_groups[0]["lr"])
        improved = (
            metrics[args.early_stop_metric] < best_metrics[args.early_stop_metric]
        )
        if improved:
            best_metrics = metrics
            best_state = deepcopy(model.state_dict())
            best_epoch = epoch
            patience_count = 0
        else:
            patience_count += 1
        print(
            f"Epoch {epoch:03d}; lr={lr:.6g}; train_loss={train_loss:.4f}; "
            f"loss={active_loss}; "
            f"val_mse={metrics['mse']:.4f}; val_mae={metrics['mae']:.4f}; "
            f"val_r2={metrics['r2']:.4f}; val_nll={metrics['nll']:.4f}; "
            f"val_gauss_nll={metrics['gaussian_nll']:.4f}; "
            f"val_zero={metrics['observed_zero_rate']:.3f}/{metrics['predicted_zero_probability']:.3f}; "
            f"pat={patience_count}/{args.patience}",
            flush=True,
        )
        if patience_count >= int(args.patience):
            break

    model.load_state_dict(best_state)
    apply_bn_curriculum(model, args, int(args.epochs), final=True)
    final_indices = (
        eval_valid_indices if args.eval_split == "valid" else eval_test_indices
    )
    final_metrics = evaluate(
        model,
        store,
        final_indices,
        args,
        kwargs,
        gaussian_sigma=gaussian_sigma,
        nb_alpha=nb_alpha,
        window_cache=window_cache,
        posterior_predictive_samples=posterior_predictive_samples,
        posterior_predictive_seed=int(args.seed),
    )
    elapsed = time.monotonic() - started
    artifact_metadata = bn_v2_artifact_metadata(model, args, graph_path)
    checkpoint_sha256 = ""
    if args.checkpoint_path is not None:
        args.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint_args = dict(vars(args))
        if artifact_metadata:
            checkpoint_args["graph_path"] = str(graph_path.resolve())
        torch.save(
            {
                "state_dict": model.state_dict(),
                "args": checkpoint_args,
                "best_epoch": best_epoch,
                "best_valid_metrics": best_metrics,
                "final_metrics": final_metrics,
                **artifact_metadata,
            },
            args.checkpoint_path,
        )
        if artifact_metadata:
            checkpoint_sha256 = sha256_file(args.checkpoint_path)

    result_artifact_metadata = {}
    if artifact_metadata:
        result_artifact_metadata = {
            **artifact_metadata,
            "checkpoint_path": (
                str(args.checkpoint_path.resolve())
                if args.checkpoint_path is not None
                else ""
            ),
            "checkpoint_sha256": checkpoint_sha256,
            "posterior_predictive_samples": posterior_predictive_samples,
        }

    append_result(
        args.results_csv,
        {
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model": "OD-ST-GraphBEAM-BN"
            if args.model_variant == "bn"
            else "OD-GraphBEAM",
            "graph_path": str(graph_path),
            "city": store.city,
            "grid_cell_size": store.grid_cell_size,
            "time_bin_size": store.time_bin_size,
            "seed": args.seed,
            "eval_split": args.eval_split,
            "node_count": store.node_count,
            "train_windows": int(train_indices.size),
            "valid_windows": int(valid_indices.size),
            "test_windows": int(test_indices.size),
            "max_train_windows_per_epoch": args.max_train_windows_per_epoch,
            "max_eval_windows": args.max_eval_windows,
            "window_batch_size": args.window_batch_size,
            "eval_window_batch_size": args.eval_window_batch_size,
            "window_cache_size": args.window_cache_size,
            "mc_uncertainty_samples": args.mc_uncertainty_samples,
            "epochs": args.epochs,
            "best_epoch": best_epoch,
            "elapsed_seconds": f"{elapsed:.2f}",
            "timesteps": args.timesteps,
            "predict_ahead": args.predict_ahead,
            "include_od_edges": kwargs["include_od_edges"],
            "temporal_lags": args.temporal_lags,
            "include_temporal_reverse_edges": args.include_temporal_reverse_edges,
            "edge_weight_transform": args.edge_weight_transform,
            "node_count_transform": args.node_count_transform,
            "include_od_node_features": args.include_od_node_features,
            "od_node_feature_transform": args.od_node_feature_transform,
            "include_node_context_features": args.include_node_context_features,
            "node_context_feature_transform": args.node_context_feature_transform,
            "include_graph_level_features": args.include_graph_level_features,
            "graph_level_feature_transform": args.graph_level_feature_transform,
            "target_lag_feature_count": kwargs["target_lag_feature_count"],
            "hidden_channels": args.hidden_channels,
            "gnn_layers": args.gnn_layers,
            "num_concepts": args.num_concepts,
            "model_variant": args.model_variant,
            **result_artifact_metadata,
            "effect_hidden_channels": args.effect_hidden_channels,
            "effect_layers": args.effect_layers,
            "lag_residual_features": args.lag_residual_features,
            "lag_residual_hidden_channels": args.lag_residual_hidden_channels,
            "persistence_residual": args.persistence_residual,
            "aggregation_mode": args.aggregation_mode,
            "evidence_pooling": args.evidence_pooling,
            "distribution": args.distribution,
            "kl_weight": args.kl_weight,
            "prior_std": args.prior_std,
            "latent_kl_weight": args.latent_kl_weight,
            "concept_kl_weight": args.concept_kl_weight,
            "edge_kl_weight": args.edge_kl_weight,
            "concept_prior_std": args.concept_prior_std,
            "edge_prior": args.edge_prior,
            "parent_temperature": args.parent_temperature,
            "sample_parents": args.sample_parents,
            "concept_free_bits": args.concept_free_bits,
            "edge_free_bits": args.edge_free_bits,
            "bn_curriculum": args.bn_curriculum,
            "bn_deterministic_epochs": args.bn_deterministic_epochs,
            "bn_anneal_epochs": args.bn_anneal_epochs,
            "bn_kl_start_fraction": args.bn_kl_start_fraction,
            "bn_parameter_kl_start_fraction": args.bn_parameter_kl_start_fraction,
            "nb_total_count_bias_init": args.nb_total_count_bias_init,
            "zinb_zero_logit_bias_init": args.zinb_zero_logit_bias_init,
            "dropout": args.dropout,
            "loss": args.loss,
            "hybrid_loss_weight": args.hybrid_loss_weight,
            "training_protocol": args.training_protocol,
            "mean_stage_epochs": args.mean_stage_epochs,
            "mean_stage_loss": args.mean_stage_loss,
            "calibration_stage_epochs": args.calibration_stage_epochs,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "early_stop_metric": args.early_stop_metric,
            **bn_runtime_fields(model),
            **{key: f"{value:.6f}" for key, value in final_metrics.items()},
        },
    )
    print(
        f"Final {args.eval_split}: mse={final_metrics['mse']:.4f}; mae={final_metrics['mae']:.4f}; "
        f"r2={final_metrics['r2']:.4f}; nll={final_metrics['nll']:.4f}; "
        f"gaussian_nll={final_metrics['gaussian_nll']:.4f}; "
        f"zero={final_metrics['observed_zero_rate']:.3f}/{final_metrics['predicted_zero_probability']:.3f}; "
        f"best_epoch={best_epoch}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
