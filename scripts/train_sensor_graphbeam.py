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
from routenam.data import SensorGraphStore  # noqa: E402
from routenam.models.st_graphbeam import STGraphBEAM  # noqa: E402
from routenam.models.st_graphbeam_bn import STGraphBEAMBN  # noqa: E402


LOSS_CHOICES = ("nll", "mse", "log1p_mse", "hybrid_mse", "hybrid_log1p_mse")
LOWER_IS_BETTER = {
    "mse",
    "mae",
    "smape",
    "mre",
    "nll",
    "predictive_nll",
    "elbo_nll",
    "gaussian_nll",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train GraphBEAM on traffic-sensor graph artifacts."
    )
    parser.add_argument("--graph_path", type=Path, required=True)
    parser.add_argument("--timesteps", type=int, default=12)
    parser.add_argument("--predict_ahead", type=int, default=0)
    parser.add_argument("--temporal_lags", type=int, default=1)
    parser.add_argument(
        "--include_temporal_reverse_edges",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--value_feature_transform",
        choices=["zscore", "linear", "log1p"],
        default="zscore",
    )
    parser.add_argument(
        "--include_node_context_features",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--include_graph_level_features",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--target_lag_feature_count", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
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
        choices=[
            "normal",
            "gaussian",
            "student_t",
            "student-t",
            "poisson",
            "negative_binomial",
        ],
        default="normal",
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
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--adam_beta2", type=float, default=0.999)
    parser.add_argument("--adam_eps", type=float, default=1e-8)
    parser.add_argument("--loss", choices=LOSS_CHOICES, default="hybrid_mse")
    parser.add_argument("--hybrid_loss_weight", type=float, default=1e-3)
    parser.add_argument(
        "--training_protocol", choices=["single", "staged"], default="staged"
    )
    parser.add_argument("--mean_stage_epochs", type=int, default=6)
    parser.add_argument(
        "--mean_stage_loss", choices=["mse", "log1p_mse"], default="mse"
    )
    parser.add_argument("--calibration_stage_epochs", type=int, default=6)
    parser.add_argument(
        "--lr_scheduler", choices=["plateau", "cosine", "none"], default="plateau"
    )
    parser.add_argument("--min_learning_rate", type=float, default=1e-6)
    parser.add_argument("--warmup_epochs", type=int, default=0)
    parser.add_argument("--plateau_factor", type=float, default=0.5)
    parser.add_argument("--plateau_patience", type=int, default=4)
    parser.add_argument("--train_fraction", type=float, default=0.70)
    parser.add_argument("--valid_fraction", type=float, default=0.15)
    parser.add_argument("--max_train_windows_per_epoch", type=int, default=0)
    parser.add_argument("--max_eval_windows", type=int, default=0)
    parser.add_argument("--crps_samples", type=int, default=64)
    parser.add_argument("--posterior_predictive_samples", type=int, default=0)
    parser.add_argument("--mc_uncertainty_samples", type=int, default=0)
    parser.add_argument("--eval_every", type=int, default=1)
    parser.add_argument(
        "--early_stop_metric", choices=sorted(LOWER_IS_BETTER), default="mse"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--results_csv",
        type=Path,
        default=PROJECT_ROOT / "results" / "sensor_graphbeam_runs.csv",
    )
    parser.add_argument("--checkpoint_path", type=Path, default=None)
    return parser.parse_args()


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
    set_seed(int(args.seed))
    torch.set_float32_matmul_precision("high")
    device = torch.device(
        args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu"
    )
    store = SensorGraphStore(args.graph_path)
    train_indices, valid_indices, test_indices = split_windows(store, args)
    rng = np.random.default_rng(int(args.seed))
    kwargs = graph_kwargs(args, device)
    sample_graph = store.build_window(start_bin=int(train_indices[0]), **kwargs)
    model = build_model(args, sample_graph).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(args.learning_rate),
        weight_decay=float(args.weight_decay),
        betas=(0.9, float(args.adam_beta2)),
        eps=float(args.adam_eps),
    )
    plateau_scheduler = None
    if args.lr_scheduler == "plateau":
        plateau_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=float(args.plateau_factor),
            patience=int(args.plateau_patience),
        )
    target_sigma = estimate_target_sigma(store, train_indices, args)
    print(
        f"Sensor-GraphBEAM {store.city}; nodes={store.node_count}; bins={store.bins}; "
        f"windows train/valid/test={train_indices.size}/{valid_indices.size}/{test_indices.size}; device={device}",
        flush=True,
    )
    best_metric = float("inf")
    best_epoch = -1
    best_state = deepcopy(model.state_dict())
    stale = 0
    started = time.time()
    for epoch in range(int(args.epochs)):
        lr = set_cosine_lr(optimizer, args, epoch)
        selected = select_train_windows(
            train_indices, max_windows=int(args.max_train_windows_per_epoch), rng=rng
        )
        active_loss = scheduled_loss_name(args, epoch)
        train_loss = train_epoch(
            model, store, selected, optimizer, args, kwargs, loss_name=active_loss
        )
        if epoch % max(int(args.eval_every), 1) != 0:
            continue
        valid_eval = select_eval_windows(
            valid_indices, max_windows=int(args.max_eval_windows)
        )
        metrics = evaluate(
            model, store, valid_eval, args, kwargs, gaussian_sigma=target_sigma
        )
        metric = float(metrics[args.early_stop_metric])
        if plateau_scheduler is not None:
            plateau_scheduler.step(metric)
            lr = float(optimizer.param_groups[0]["lr"])
        if metric < best_metric:
            best_metric = metric
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
            stale = 0
        else:
            if epoch >= max(0, int(args.mean_stage_epochs)):
                stale += 1
            else:
                stale = 0
        print(
            f"Epoch {epoch:03d}; lr={lr:.6g}; train_loss={train_loss:.4f}; loss={active_loss}; "
            f"val_mse={metrics['mse']:.4f}; val_mae={metrics['mae']:.4f}; "
            f"val_r2={metrics['r2']:.4f}; val_nll={metrics['nll']:.4f}; "
            f"val_gauss_nll={metrics['gaussian_nll']:.4f}; pat={stale}/{args.patience}",
            flush=True,
        )
        if stale >= int(args.patience):
            break
    model.load_state_dict(best_state)
    test_eval = select_eval_windows(
        test_indices, max_windows=int(args.max_eval_windows)
    )
    final = evaluate(
        model,
        store,
        test_eval,
        args,
        kwargs,
        gaussian_sigma=target_sigma,
        posterior_predictive_samples=posterior_predictive_samples,
        posterior_predictive_seed=int(args.seed),
    )
    elapsed = time.time() - started
    artifact_metadata = bn_v2_artifact_metadata(model, args, args.graph_path)
    checkpoint_sha256 = ""
    if args.checkpoint_path is not None:
        args.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint_args = dict(vars(args))
        if artifact_metadata:
            checkpoint_args["graph_path"] = str(args.graph_path.resolve())
        torch.save(
            {
                "state_dict": model.state_dict(),
                "args": checkpoint_args,
                "best_epoch": best_epoch,
                "best_valid_metric": best_metric,
                "final_metrics": final,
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
            "model": "Sensor-ST-GraphBEAM-BN"
            if args.model_variant == "bn"
            else "Sensor-GraphBEAM",
            "graph_path": str(args.graph_path),
            "city": store.city,
            "seed": args.seed,
            "node_count": store.node_count,
            "bins": store.bins,
            "train_windows": int(train_indices.size),
            "valid_windows": int(valid_indices.size),
            "test_windows": int(test_indices.size),
            "max_train_windows_per_epoch": args.max_train_windows_per_epoch,
            "max_eval_windows": args.max_eval_windows,
            "mc_uncertainty_samples": args.mc_uncertainty_samples,
            "epochs": args.epochs,
            "best_epoch": best_epoch,
            "elapsed_seconds": f"{elapsed:.2f}",
            "timesteps": args.timesteps,
            "predict_ahead": args.predict_ahead,
            "temporal_lags": args.temporal_lags,
            "include_node_context_features": args.include_node_context_features,
            "include_graph_level_features": args.include_graph_level_features,
            "hidden_channels": args.hidden_channels,
            "gnn_layers": args.gnn_layers,
            "num_concepts": args.num_concepts,
            "model_variant": args.model_variant,
            **result_artifact_metadata,
            "aggregation_mode": args.aggregation_mode,
            "evidence_pooling": args.evidence_pooling,
            "distribution": args.distribution,
            "latent_kl_weight": args.latent_kl_weight,
            "concept_kl_weight": args.concept_kl_weight,
            "edge_kl_weight": args.edge_kl_weight,
            "concept_prior_std": args.concept_prior_std,
            "edge_prior": args.edge_prior,
            "parent_temperature": args.parent_temperature,
            "sample_parents": args.sample_parents,
            "loss": args.loss,
            "hybrid_loss_weight": args.hybrid_loss_weight,
            "training_protocol": args.training_protocol,
            "mean_stage_epochs": args.mean_stage_epochs,
            "mean_stage_loss": args.mean_stage_loss,
            "calibration_stage_epochs": args.calibration_stage_epochs,
            "lr_scheduler": args.lr_scheduler,
            "adam_beta2": args.adam_beta2,
            "adam_eps": args.adam_eps,
            **final,
        },
    )
    print(
        f"Final test: mse={final['mse']:.4f}; mae={final['mae']:.4f}; "
        f"r2={final['r2']:.4f}; nll={final['nll']:.4f}; "
        f"gaussian_nll={final['gaussian_nll']:.4f}; best_epoch={best_epoch}",
        flush=True,
    )
    return 0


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
        return STGraphBEAMBN(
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
        )
    return STGraphBEAM(**common)


def graph_kwargs(args: argparse.Namespace, device: torch.device) -> dict[str, object]:
    return {
        "timesteps": int(args.timesteps),
        "predict_ahead": int(args.predict_ahead),
        "target_lag_feature_count": max(
            int(args.target_lag_feature_count),
            int(args.lag_residual_features),
            int(
                bool(args.persistence_residual)
                and str(args.model_variant).lower() == "bn"
            ),
        ),
        "temporal_lags": int(args.temporal_lags),
        "include_temporal_reverse_edges": bool(args.include_temporal_reverse_edges),
        "value_feature_transform": args.value_feature_transform,
        "include_node_context_features": bool(args.include_node_context_features),
        "include_graph_level_features": bool(args.include_graph_level_features),
        "device": device,
    }


def split_windows(
    store: SensorGraphStore, args: argparse.Namespace
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_windows = store.bins - int(args.timesteps) - int(args.predict_ahead)
    if n_windows < 10:
        raise ValueError(f"Too few sensor windows: {n_windows}")
    indices = np.arange(n_windows, dtype=np.int32)
    train_end = max(1, int(np.floor(n_windows * float(args.train_fraction))))
    valid_size = max(1, int(np.floor(n_windows * float(args.valid_fraction))))
    valid_end = min(n_windows, train_end + valid_size)
    return indices[:train_end], indices[train_end:valid_end], indices[valid_end:]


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


def estimate_target_sigma(
    store: SensorGraphStore, indices: np.ndarray, args: argparse.Namespace
) -> float:
    target_bins = indices + int(args.timesteps) + int(args.predict_ahead)
    values = (
        store.data["values"][target_bins].astype(np.float64, copy=False).reshape(-1)
    )
    return max(float(values.std()), 1e-6)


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
        output.prediction.device, output.prediction.dtype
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


def scheduled_loss_name(args: argparse.Namespace, epoch: int) -> str:
    if str(args.training_protocol) == "single":
        return str(args.loss)
    if epoch < max(0, int(args.mean_stage_epochs)):
        return str(args.mean_stage_loss)
    calibration_epochs = max(0, int(args.calibration_stage_epochs))
    if calibration_epochs > 0 and epoch >= max(
        0, int(args.epochs) - calibration_epochs
    ):
        return "nll"
    return str(args.loss)


def set_cosine_lr(
    optimizer: torch.optim.Optimizer, args: argparse.Namespace, epoch: int
) -> float:
    if str(args.lr_scheduler) != "cosine":
        return float(optimizer.param_groups[0]["lr"])
    if int(args.warmup_epochs) > 0 and epoch < int(args.warmup_epochs):
        lr = float(args.learning_rate) * float(epoch + 1) / float(args.warmup_epochs)
    else:
        decay_epochs = max(int(args.epochs) - int(args.warmup_epochs) - 1, 1)
        progress = min(max(epoch - int(args.warmup_epochs), 0) / decay_epochs, 1.0)
        lr = float(args.min_learning_rate) + 0.5 * (
            float(args.learning_rate) - float(args.min_learning_rate)
        ) * (1.0 + math.cos(math.pi * progress))
    for group in optimizer.param_groups:
        group["lr"] = lr
    return float(lr)


def train_epoch(
    model: STGraphBEAM,
    store: SensorGraphStore,
    indices: np.ndarray,
    optimizer,
    args: argparse.Namespace,
    kwargs: dict[str, object],
    *,
    loss_name: str | None = None,
) -> float:
    model.train()
    total = 0.0
    optimizer.zero_grad(set_to_none=True)
    active_loss = str(loss_name or args.loss)
    for start_bin in indices:
        graph = store.build_window(start_bin=int(start_bin), **kwargs)
        loss, _components = compute_training_loss(
            model,
            graph,
            loss_name=active_loss,
            hybrid_loss_weight=float(args.hybrid_loss_weight),
        )
        loss.backward()
        total += float(loss.detach().item())
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return total / max(int(indices.size), 1)


@torch.no_grad()
def evaluate(
    model: STGraphBEAM,
    store: SensorGraphStore,
    indices: np.ndarray,
    args: argparse.Namespace,
    kwargs: dict[str, object],
    *,
    gaussian_sigma: float,
    posterior_predictive_samples: int = 0,
    posterior_predictive_seed: int | None = None,
) -> dict[str, float]:
    model.eval()
    pp_sample_count = int(posterior_predictive_samples)
    if pp_sample_count == 1 or pp_sample_count < 0:
        raise ValueError("posterior_predictive_samples must be 0 or at least 2")
    if pp_sample_count > 0 and not isinstance(model, STGraphBEAMBN):
        raise ValueError("posterior-predictive evaluation is available only for BN")
    accumulator = MetricAccumulator(gaussian_sigma=gaussian_sigma)
    predictive_nll_sum = 0.0
    predictive_crps_sum = 0.0
    elbo_window_sum = 0.0
    target_count = 0
    bn_sums: dict[str, float] = {}
    bn_windows = 0
    posterior_predictive_nll_sum = 0.0
    posterior_predictive_crps_sum = 0.0
    for posterior_predictive_batch, start_bin in enumerate(indices):
        graph = store.build_window(start_bin=int(start_bin), **kwargs)
        output = model(graph)
        target = graph.target.reshape(output.prediction.shape).to(
            output.prediction.device, output.prediction.dtype
        )
        log_prob = output.distribution.log_prob(target)
        predictive_nll_sum += float((-log_prob).sum().item())
        crps = predictive_distribution_crps(
            output.distribution,
            target,
            sample_count=int(getattr(args, "crps_samples", 64)),
        )
        predictive_crps_sum += float(crps.sum().item())
        elbo_window_sum += float((-log_prob).mean().item() + output.kl.item())
        target_count += int(target.numel())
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
        if update_bn_diagnostics(model, output, graph, args, bn_sums):
            bn_windows += 1
    metrics = accumulator.compute().as_dict()
    predictive_nll = predictive_nll_sum / max(target_count, 1)
    predictive_crps = predictive_crps_sum / max(target_count, 1)
    metrics["predictive_nll"] = predictive_nll
    metrics["conditional_nll"] = predictive_nll
    metrics["elbo_nll"] = elbo_window_sum / max(int(indices.size), 1)
    metrics["nll"] = predictive_nll
    metrics["predictive_crps"] = predictive_crps
    metrics["conditional_crps"] = predictive_crps
    metrics["crps"] = predictive_crps
    if pp_sample_count > 0:
        metrics["posterior_predictive_nll"] = posterior_predictive_nll_sum / max(
            target_count, 1
        )
        metrics["posterior_predictive_crps"] = posterior_predictive_crps_sum / max(
            target_count, 1
        )
        metrics["nll"] = metrics["posterior_predictive_nll"]
        metrics["crps"] = metrics["posterior_predictive_crps"]
    if bn_windows:
        for key, value in bn_sums.items():
            metrics[key] = value / bn_windows
    return metrics


def update_bn_diagnostics(
    model: torch.nn.Module,
    output,
    graph,
    args: argparse.Namespace,
    sums: dict[str, float],
) -> bool:
    updated = False

    def add(name: str, tensor: torch.Tensor | None) -> None:
        nonlocal updated
        if tensor is None:
            return
        sums[name] = sums.get(name, 0.0) + float(
            tensor.detach().to(torch.float32).mean().item()
        )
        updated = True

    add("bn_parent_entropy", getattr(output, "parent_entropy", None))
    add("bn_parent_effective_count", getattr(output, "parent_effective_count", None))
    add("bn_parent_max_probability", getattr(output, "parent_max_probability", None))
    add("bn_concept_posterior_scale", getattr(output, "concept_posterior_scale", None))
    add("bn_concept_kl", getattr(output, "concept_kl", None))
    add("bn_edge_kl", getattr(output, "edge_kl", None))

    edge_type_prob = getattr(output, "parent_edge_type_probability", None)
    if edge_type_prob is not None:
        max_edge_type = edge_type_prob.detach().to(torch.float32).amax(dim=-1).mean()
        sums["bn_parent_edge_type_max_probability"] = sums.get(
            "bn_parent_edge_type_max_probability", 0.0
        ) + float(max_edge_type.item())
        updated = True

    sample_count = int(getattr(args, "mc_uncertainty_samples", 0))
    if sample_count > 0 and hasattr(model, "posterior_predictive_components"):
        components = model.posterior_predictive_components(
            graph, sample_count=sample_count
        )
        for name, tensor in components.items():
            sums[f"bn_mc_{name}"] = sums.get(f"bn_mc_{name}", 0.0) + float(
                tensor.detach().to(torch.float32).mean().item()
            )
        updated = True
    return updated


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


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


if __name__ == "__main__":
    raise SystemExit(main())
