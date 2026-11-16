#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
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

from routenam.config import TrainingConfig  # noqa: E402
from routenam.data import build_grid_spatiotemporal_graph, create_dataloaders, load_data  # noqa: E402
from routenam.scoring import split_citywide_inputs  # noqa: E402
from routenam.metrics import SMAPELoss, mean_relative_error, r2_score  # noqa: E402
from routenam.models.st_graphbeam import STGraphBEAM  # noqa: E402


LOSS_CHOICES = ("nll", "hybrid_mse", "hybrid_log1p_mse")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ST-GraphBEAM on a citywide demand dataset.")
    parser.add_argument("--city", default="Hanover")
    parser.add_argument("--time_bin_size", type=float, default=3)
    parser.add_argument("--grid_cell_size", type=int, default=1000)
    parser.add_argument("--timesteps", type=int, default=4)
    parser.add_argument("--predict_ahead", type=int, default=0)
    parser.add_argument("--temporal_lags", type=int, default=1)
    parser.add_argument("--include_temporal_reverse_edges", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--target_lag_feature_count", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--min_learning_rate", type=float, default=0.0)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--adam_beta2", type=float, default=0.999)
    parser.add_argument("--adam_eps", type=float, default=1e-8)
    parser.add_argument("--hidden_channels", type=int, default=64)
    parser.add_argument("--gnn_layers", type=int, default=2)
    parser.add_argument("--num_concepts", type=int, default=16)
    parser.add_argument("--effect_hidden_channels", type=int, default=0)
    parser.add_argument("--effect_layers", type=int, default=1)
    parser.add_argument("--lag_residual_features", type=int, default=0)
    parser.add_argument("--lag_residual_hidden_channels", type=int, default=0)
    parser.add_argument("--persistence_residual", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--distribution", choices=["negative_binomial", "poisson"], default="negative_binomial")
    parser.add_argument("--kl_weight", type=float, default=1e-5)
    parser.add_argument("--prior_std", type=float, default=1.0)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--lr_scheduler", choices=["none", "cosine", "plateau"], default="none")
    parser.add_argument("--warmup_epochs", type=int, default=0)
    parser.add_argument("--plateau_factor", type=float, default=0.5)
    parser.add_argument("--plateau_patience", type=int, default=8)
    parser.add_argument("--loss", choices=LOSS_CHOICES, default="nll")
    parser.add_argument("--hybrid_loss_weight", type=float, default=0.05)
    parser.add_argument("--early_stop_metric", choices=["smape", "mse", "mae", "mre", "nll"], default="smape")
    parser.add_argument(
        "--eval_split",
        choices=["valid", "test"],
        default="valid",
        help="Split used for the final reported metrics. Training and early stopping still use validation.",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--data_dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--results_csv", type=Path, default=PROJECT_ROOT / "results" / "st_graphbeam_runs.csv")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def make_config(args: argparse.Namespace) -> TrainingConfig:
    return TrainingConfig(
        random_seed=args.seed,
        city=args.city,
        grid_cell_size=args.grid_cell_size,
        time_bin_size=args.time_bin_size,
        timesteps=args.timesteps,
        predict_ahead=args.predict_ahead,
        batch_size=args.batch_size,
        data_dir=args.data_dir,
        single_cell=False,
    )


def move_batch_to_device(batch, device: torch.device):
    inputs, y = batch
    x_demand, x_supply, x_add, x_static = split_citywide_inputs(inputs)
    return (
        x_demand.detach().to(device),
        x_supply.detach().to(device),
        x_add.detach().to(device),
        None if x_static is None else x_static.detach().to(device),
        y.detach().to(device),
    )


def graph_build_kwargs(args: argparse.Namespace, dataset=None) -> dict[str, object]:
    target_lag_feature_count = max(
        int(args.target_lag_feature_count),
        int(args.lag_residual_features),
        1 if args.persistence_residual else 0,
    )
    kwargs = {
        "temporal_lags": args.temporal_lags,
        "include_temporal_reverse_edges": args.include_temporal_reverse_edges,
        "target_lag_feature_count": target_lag_feature_count,
    }
    if target_lag_feature_count > 0 and dataset is not None and not getattr(dataset.config, "no_normalize", False):
        kwargs["lag_demand_mean"] = float(dataset.means[0])
        kwargs["lag_demand_std"] = float(dataset.stds[0])
    return kwargs


def batch_to_graph(
    batch,
    device: torch.device,
    *,
    temporal_lags: int = 1,
    include_temporal_reverse_edges: bool = False,
    target_lag_feature_count: int = 0,
    lag_demand_mean: float | None = None,
    lag_demand_std: float | None = None,
):
    x_demand, x_supply, x_add, x_static, y = move_batch_to_device(batch, device)
    return (
        build_grid_spatiotemporal_graph(
            x_demand,
            x_supply,
            x_add,
            y,
            static_spatial=x_static,
            temporal_lags=temporal_lags,
            include_temporal_reverse_edges=include_temporal_reverse_edges,
            target_lag_feature_count=target_lag_feature_count,
            lag_demand_mean=lag_demand_mean,
            lag_demand_std=lag_demand_std,
        ),
        y,
    )


def train_epoch(
    model,
    train_dl,
    optimizer,
    device: torch.device,
    graph_kwargs: dict[str, object] | None = None,
    loss_name: str = "nll",
    hybrid_loss_weight: float = 0.0,
    grad_clip: float = 1.0,
) -> float:
    model.train()
    total = 0.0
    graph_kwargs = graph_kwargs or {}
    for batch in train_dl:
        graph, _ = batch_to_graph(batch, device, **graph_kwargs)
        optimizer.zero_grad(set_to_none=True)
        loss, _components = compute_training_loss(
            model,
            graph,
            loss_name=loss_name,
            hybrid_loss_weight=hybrid_loss_weight,
        )
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        total += loss.item()
    return total / max(len(train_dl), 1)


def compute_training_loss(
    model: STGraphBEAM,
    graph,
    *,
    loss_name: str = "nll",
    hybrid_loss_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Return optimization loss plus detached diagnostics.

    ``nll`` preserves the probabilistic objective. The hybrid losses add a
    supervised mean objective, which is useful here because validation is judged
    primarily by point-forecast metrics such as SMAPE/MSE/R2.
    """

    if loss_name not in LOSS_CHOICES:
        raise ValueError(f"Unsupported loss {loss_name!r}; expected one of {LOSS_CHOICES}")
    output = model(graph)
    target = graph.target.reshape(output.prediction.shape).to(
        device=output.prediction.device,
        dtype=output.prediction.dtype,
    )
    nll = -output.distribution.log_prob(target).mean() + output.kl
    mse = nn.functional.mse_loss(output.prediction, target)
    log1p_mse = nn.functional.mse_loss(
        torch.log1p(output.prediction.clamp_min(0.0)),
        torch.log1p(target.clamp_min(0.0)),
    )

    if loss_name == "hybrid_mse":
        loss = nll + float(hybrid_loss_weight) * mse
    elif loss_name == "hybrid_log1p_mse":
        loss = nll + float(hybrid_loss_weight) * log1p_mse
    else:
        loss = nll

    return loss, {
        "loss": loss.detach(),
        "nll": nll.detach(),
        "mse": mse.detach(),
        "log1p_mse": log1p_mse.detach(),
    }


@torch.no_grad()
def evaluate(model, data_dl, device: torch.device, graph_kwargs: dict[str, object] | None = None) -> dict[str, float]:
    model.eval()
    mse = nn.MSELoss()
    mae = nn.L1Loss()
    smape = SMAPELoss()
    totals = {"nll": 0.0, "elbo_nll": 0.0, "mse": 0.0, "mae": 0.0, "smape": 0.0, "mre": 0.0, "r2": 0.0}
    graph_kwargs = graph_kwargs or {}
    for batch in data_dl:
        graph, y = batch_to_graph(batch, device, **graph_kwargs)
        output = model(graph)
        target = graph.target.reshape(output.prediction.shape)
        pred_grid = output.prediction.reshape(y.shape)
        target_grid = target.reshape(y.shape)
        predictive_nll = -output.distribution.log_prob(target).mean()
        totals["nll"] += predictive_nll.item()
        totals["elbo_nll"] += (predictive_nll + output.kl).item()
        totals["mse"] += mse(pred_grid, target_grid).item()
        totals["mae"] += mae(pred_grid, target_grid).item()
        totals["smape"] += smape(pred_grid, target_grid).item()
        totals["mre"] += mean_relative_error(pred_grid.unsqueeze(0).cpu(), target_grid.unsqueeze(0).cpu(), warn_on_empty=False)
        totals["r2"] += r2_score(pred_grid.cpu(), target_grid.cpu())
    return {key: value / max(len(data_dl), 1) for key, value in totals.items()}


def append_result(path: Path, row: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(row.keys())
    rows: list[dict[str, str]] = []
    if path.exists():
        with path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            existing_fields = list(reader.fieldnames or [])
            rows = list(reader)
        fieldnames = existing_fields + [key for key in fieldnames if key not in existing_fields]

    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for existing_row in rows:
            writer.writerow(existing_row)
        writer.writerow(row)


def set_cosine_lr(optimizer: torch.optim.Optimizer, args: argparse.Namespace, epoch: int) -> float:
    if args.lr_scheduler != "cosine":
        return optimizer.param_groups[0]["lr"]

    if args.warmup_epochs > 0 and epoch < args.warmup_epochs:
        lr = args.learning_rate * float(epoch + 1) / float(args.warmup_epochs)
    else:
        decay_epochs = max(args.epochs - args.warmup_epochs - 1, 1)
        progress = min(max(epoch - args.warmup_epochs, 0) / decay_epochs, 1.0)
        lr = args.min_learning_rate + 0.5 * (args.learning_rate - args.min_learning_rate) * (
            1.0 + math.cos(math.pi * progress)
        )
    for group in optimizer.param_groups:
        group["lr"] = lr
    return lr


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device_name = args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)

    config = make_config(args)
    config, matrix = load_data(config)
    test_dl, train_dl, valid_dl = create_dataloaders(matrix, config)
    graph_kwargs = graph_build_kwargs(args, train_dl.dataset)

    sample_batch = next(iter(train_dl))
    sample_graph, _ = batch_to_graph(sample_batch, device, **graph_kwargs)
    model = STGraphBEAM(
        in_features=sample_graph.node_features.size(1),
        num_concepts=args.num_concepts,
        hidden_channels=args.hidden_channels,
        gnn_layers=args.gnn_layers,
        distribution=args.distribution,
        prior_std=args.prior_std,
        kl_weight=args.kl_weight,
        dropout=args.dropout,
        effect_hidden_channels=args.effect_hidden_channels,
        effect_layers=args.effect_layers,
        num_edge_types=sample_graph.num_edge_types,
        lag_residual_features=args.lag_residual_features,
        lag_residual_hidden_channels=args.lag_residual_hidden_channels,
        persistence_residual=args.persistence_residual,
    ).to(device)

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
    best_state = deepcopy(model.state_dict())
    best_metrics = {args.early_stop_metric: float("inf")}
    best_epoch = -1
    patience_count = 0
    started = time.monotonic()

    for epoch in range(args.epochs):
        lr = set_cosine_lr(optimizer, args, epoch)
        train_loss = train_epoch(
            model,
            train_dl,
            optimizer,
            device,
            graph_kwargs,
            loss_name=args.loss,
            hybrid_loss_weight=args.hybrid_loss_weight,
        )
        metrics = evaluate(model, valid_dl, device, graph_kwargs)
        if plateau_scheduler is not None:
            plateau_scheduler.step(metrics[args.early_stop_metric])
            lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch:03d}; lr={lr:.6g}; train_loss={train_loss:.4f}; "
            f"val_nll={metrics['nll']:.4f}; val_smape={metrics['smape']:.4f}; "
            f"val_mae={metrics['mae']:.4f}; val_mse={metrics['mse']:.4f}; val_mre={metrics['mre']:.4f}; "
            f"pat={patience_count}/{args.patience}",
            flush=True,
        )
        if metrics[args.early_stop_metric] < best_metrics[args.early_stop_metric]:
            best_metrics = metrics
            best_state = deepcopy(model.state_dict())
            best_epoch = epoch
            patience_count = 0
        else:
            patience_count += 1
            if patience_count >= args.patience:
                break

    model.load_state_dict(best_state)
    eval_dl = valid_dl if args.eval_split == "valid" else test_dl
    final_metrics = evaluate(model, eval_dl, device, graph_kwargs)
    elapsed = time.monotonic() - started
    print(f"Best epoch: {best_epoch}")
    print(
        f"MSE: {final_metrics['mse']:.2f}; MAE: {final_metrics['mae']:.2f}; "
        f"SMAPE: {final_metrics['smape']:.2f}; MRE: {final_metrics['mre']:.2f}; "
        f"R2: {final_metrics['r2']:.2f}; NLL: {final_metrics['nll']:.2f}"
    )
    append_result(
        args.results_csv,
        {
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "city": args.city,
            "time_bin_size": args.time_bin_size,
            "model": "ST-GraphBEAM",
            "seed": args.seed,
            "static_spatial_feature_count": config.static_spatial_feature_count,
            "static_spatial_feature_names": "|".join(config.static_spatial_feature_names),
            "epochs": args.epochs,
            "best_epoch": best_epoch,
            "patience": args.patience,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "min_learning_rate": args.min_learning_rate,
            "weight_decay": args.weight_decay,
            "adam_beta2": args.adam_beta2,
            "adam_eps": args.adam_eps,
            "hidden_channels": args.hidden_channels,
            "gnn_layers": args.gnn_layers,
            "num_concepts": args.num_concepts,
            "effect_hidden_channels": args.effect_hidden_channels,
            "effect_layers": args.effect_layers,
            "temporal_lags": args.temporal_lags,
            "include_temporal_reverse_edges": args.include_temporal_reverse_edges,
            "target_lag_feature_count": graph_kwargs["target_lag_feature_count"],
            "lag_residual_features": args.lag_residual_features,
            "lag_residual_hidden_channels": args.lag_residual_hidden_channels,
            "persistence_residual": args.persistence_residual,
            "distribution": args.distribution,
            "kl_weight": args.kl_weight,
            "prior_std": args.prior_std,
            "dropout": args.dropout,
            "lr_scheduler": args.lr_scheduler,
            "warmup_epochs": args.warmup_epochs,
            "plateau_factor": args.plateau_factor,
            "plateau_patience": args.plateau_patience,
            "loss": args.loss,
            "hybrid_loss_weight": args.hybrid_loss_weight,
            "early_stop_metric": args.early_stop_metric,
            "eval_split": args.eval_split,
            "device": str(device),
            "elapsed_seconds": f"{elapsed:.2f}",
            **{key: f"{value:.6f}" for key, value in final_metrics.items()},
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
