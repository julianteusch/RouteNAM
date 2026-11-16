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
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
SCRIPTS = PROJECT_ROOT / "scripts"
for path in (SRC, SCRIPTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from routenam.scoring import MetricAccumulator, predictive_distribution_crps  # noqa: E402
from routenam.config import TrainingConfig  # noqa: E402
from routenam.data import create_dataloaders, load_data  # noqa: E402
from routenam.models.st_graphbeam import STGraphBEAM  # noqa: E402
from routenam.models.st_graphbeam_bn import STGraphBEAMBN  # noqa: E402
from routenam.graph_paths import find_data_file  # noqa: E402
from routenam.synthetic import SyntheticSTExplainabilityConfig, write_synthetic_st_explainability  # noqa: E402
from train_st_graphbeam import (  # noqa: E402
    batch_to_graph,
    compute_training_loss,
    graph_build_kwargs,
)


PLANTED_CONCEPTS = (
    "target_memory",
    "neighbor_spillover",
    "event_zone_pulse",
    "commute_corridor",
    "supply_pressure",
)

BN_V2_ARTIFACT_SCHEMA = "st_graphbeam_bn_v2"
BN_V2_SEMANTICS_VERSION = 2
FROZEN_SYNTHETIC_SEED = 13
FROZEN_SYNTHETIC_DATA_SHA256 = (
    "05a232e811b9001a7f1c4edfdb8129fe9ed4c842db10422f7a72adbb0f3dbebc"
)
# The truth .npz is checked by content, not by file bytes: the zip container stores
# timestamps, and the three derived float fields below can differ in the last float32
# bit across numerical libraries. All other truth arrays must match exactly.
FROZEN_SYNTHETIC_TRUTH_CONTENT_SHA256 = (
    "85fe28797be9348ae0e5b1e5358aafa0dfcfa608a09d28532f3652e0a5fad50b"
)
FROZEN_SYNTHETIC_TRUTH_FLOAT_MOMENTS = {
    "aleatoric_std": (273335.07383191586, 1015621.2615801162),
    "dispersion": (8999.119641944766, 656.8747310400892),
    "mu": (496267.2869191766, 5217473.80431509),
}
FROZEN_SYNTHETIC_TRUTH_FLOAT_RTOL = 1e-6


@dataclass(frozen=True)
class SyntheticArtifactPaths:
    data_path: Path
    truth_path: Path
    data_sha256: str
    truth_sha256: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train/evaluate ST-GraphBEAM on SyntheticSTExplain.")
    parser.add_argument("--city", default="SyntheticSTExplainEasy")
    parser.add_argument("--data_dir", type=Path, default=PROJECT_ROOT / "data" / "synthetic_explainability")
    parser.add_argument("--truth_path", type=Path, default=None)
    parser.add_argument("--generate_dataset", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--overwrite_dataset", action="store_true")
    parser.add_argument("--synthetic_steps", type=int, default=2048)
    parser.add_argument("--synthetic_rows", type=int, default=8)
    parser.add_argument("--synthetic_cols", type=int, default=8)
    parser.add_argument("--synthetic_seed", type=int, default=13)
    parser.add_argument("--synthetic_difficulty", choices=["easy", "standard"], default="easy")
    parser.add_argument("--grid_cell_size", type=int, default=1000)
    parser.add_argument("--time_bin_size", type=float, default=1.0)
    parser.add_argument("--timesteps", type=int, default=4)
    parser.add_argument("--model_variant", choices=["graphbeam", "bn"], default="graphbeam")
    parser.add_argument(
        "--predict_ahead",
        type=int,
        default=-1,
        help="Use -1 for next-step alignment under the repository target-index convention.",
    )
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=1.5e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--hidden_channels", type=int, default=64)
    parser.add_argument("--gnn_layers", type=int, default=2)
    parser.add_argument("--num_concepts", type=int, default=5)
    parser.add_argument("--effect_hidden_channels", type=int, default=16)
    parser.add_argument("--effect_layers", type=int, default=2)
    parser.add_argument("--temporal_lags", type=int, default=1)
    parser.add_argument("--include_temporal_reverse_edges", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--lag_residual_features", type=int, default=0)
    parser.add_argument("--lag_residual_hidden_channels", type=int, default=8)
    parser.add_argument("--persistence_residual", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--distribution", choices=["negative_binomial", "poisson"], default="negative_binomial")
    parser.add_argument("--kl_weight", type=float, default=1e-6)
    parser.add_argument("--prior_std", type=float, default=1.0)
    parser.add_argument("--latent_kl_weight", type=float, default=1e-3)
    parser.add_argument("--concept_kl_weight", type=float, default=None)
    parser.add_argument("--edge_kl_weight", type=float, default=None)
    parser.add_argument("--concept_prior_std", type=float, default=1.0)
    parser.add_argument("--edge_prior", choices=["uniform", "edge_weight"], default="edge_weight")
    parser.add_argument("--parent_temperature", type=float, default=1.0)
    parser.add_argument("--sample_parents", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--concept_free_bits", type=float, default=0.0)
    parser.add_argument("--edge_free_bits", type=float, default=0.0)
    parser.add_argument("--bn_curriculum", choices=["none", "teacher_free"], default="none")
    parser.add_argument("--bn_deterministic_epochs", type=int, default=0)
    parser.add_argument("--bn_anneal_epochs", type=int, default=0)
    parser.add_argument("--bn_kl_start_fraction", type=float, default=1.0)
    parser.add_argument("--bn_parameter_kl_start_fraction", type=float, default=1.0)
    parser.add_argument("--dropout", type=float, default=0.02)
    parser.add_argument("--loss", choices=["nll", "hybrid_mse", "hybrid_log1p_mse"], default="hybrid_log1p_mse")
    parser.add_argument("--hybrid_loss_weight", type=float, default=0.2)
    parser.add_argument("--early_stop_metric", choices=["mse", "mae", "nll"], default="mse")
    parser.add_argument("--crps_samples", type=int, default=64)
    parser.add_argument("--posterior_predictive_samples", type=int, default=0)
    parser.add_argument("--seeds", nargs="*", type=int, default=[42, 43, 44])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--ood_event_intensity", type=float, default=1.5)
    parser.add_argument(
        "--epistemic_method",
        choices=["analytic_head", "mc_posterior", "hybrid"],
        default="mc_posterior",
        help=(
            "How to report epistemic uncertainty. analytic_head uses the additive-head variance; "
            "mc_posterior uses posterior predictive mean variance; hybrid combines both variances."
        ),
    )
    parser.add_argument("--epistemic_samples", type=int, default=16)
    parser.add_argument("--evidence_active_threshold", type=float, default=0.10)
    parser.add_argument(
        "--run_label",
        default="",
        help="Optional label included in output rows so synthetic tuning runs do not overwrite each other.",
    )
    parser.add_argument(
        "--checkpoint_dir",
        type=Path,
        default=None,
        help="Optional directory for per-seed model checkpoints and run metadata.",
    )
    parser.add_argument(
        "--checkpoint_path",
        type=Path,
        default=None,
        help="Exact checkpoint path; requires one seed and is mutually exclusive with checkpoint_dir.",
    )
    parser.add_argument("--results_csv", type=Path, default=PROJECT_ROOT / "results" / "synthetic_st_explainability.csv")
    parser.add_argument("--overwrite_results", action="store_true")
    parser.add_argument("--table_tex", type=Path, default=PROJECT_ROOT / "results" / "synthetic" / "synthetic_explainability_results.tex")
    parser.add_argument("--figure_dir", type=Path, default=PROJECT_ROOT / "results" / "synthetic")
    parser.add_argument("--max_plot_points", type=int, default=6000)
    return parser.parse_args()


def ensure_synthetic_dataset(args: argparse.Namespace) -> None:
    if args.model_variant == "bn":
        if args.generate_dataset:
            raise ValueError("BN-v2 final runs require --no-generate_dataset")
        return
    if not args.generate_dataset:
        return
    probe = TrainingConfig(
        city=args.city,
        grid_cell_size=args.grid_cell_size,
        time_bin_size=args.time_bin_size,
        data_dir=args.data_dir,
    )
    if not args.overwrite_dataset:
        try:
            find_data_file(probe)
            return
        except FileNotFoundError:
            pass

    synthetic_config = SyntheticSTExplainabilityConfig(
        city=args.city,
        steps=args.synthetic_steps,
        rows=args.synthetic_rows,
        cols=args.synthetic_cols,
        grid_cell_size=args.grid_cell_size,
        time_bin_size=args.time_bin_size,
        seed=args.synthetic_seed,
        difficulty=args.synthetic_difficulty,
    )
    paths = write_synthetic_st_explainability(args.data_dir, synthetic_config, overwrite=args.overwrite_dataset)
    print(f"generated_synthetic_data={paths.data_path}", flush=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_run_boundary(args: argparse.Namespace) -> None:
    seeds = [int(seed) for seed in args.seeds]
    if args.checkpoint_dir is not None and args.checkpoint_path is not None:
        raise ValueError("checkpoint_dir and checkpoint_path are mutually exclusive")
    if args.checkpoint_path is not None and len(seeds) != 1:
        raise ValueError("checkpoint_path requires exactly one seed")

    posterior_samples = int(args.posterior_predictive_samples)
    if args.model_variant != "bn":
        if posterior_samples != 0:
            raise ValueError("posterior_predictive_samples is available only for BN")
        return
    if not seeds:
        raise ValueError("At least one model seed is required")
    if len(seeds) != len(set(seeds)):
        raise ValueError("Model seeds must be unique")
    if len(seeds) != 1:
        raise ValueError("BN-v2 final runs require exactly one seed per process")
    if int(args.crps_samples) < 2:
        raise ValueError("crps_samples must be at least 2")
    if args.generate_dataset:
        raise ValueError("BN-v2 final runs require --no-generate_dataset")
    if args.overwrite_dataset:
        raise ValueError("BN-v2 final runs must never overwrite the frozen dataset")
    if int(args.synthetic_seed) != FROZEN_SYNTHETIC_SEED:
        raise ValueError(
            f"BN-v2 final runs require synthetic_seed={FROZEN_SYNTHETIC_SEED}"
        )
    if args.early_stop_metric != "nll":
        raise ValueError("BN-v2 final runs require early_stop_metric=nll")
    if posterior_samples < 2:
        raise ValueError(
            "BN-v2 final runs require at least two posterior-predictive samples"
        )
    if args.checkpoint_dir is None and args.checkpoint_path is None:
        raise ValueError("BN-v2 final runs require a checkpoint output")


def resolve_synthetic_artifacts(args: argparse.Namespace) -> SyntheticArtifactPaths:
    probe = TrainingConfig(
        city=args.city,
        grid_cell_size=args.grid_cell_size,
        time_bin_size=args.time_bin_size,
        data_dir=args.data_dir,
    )
    data_path = find_data_file(probe).resolve()
    if data_path.suffix != ".npy":
        raise RuntimeError(f"Expected loader-compatible .npy data, got {data_path}")
    truth_path = find_truth_path(args, data_path.name).resolve()
    if not truth_path.is_file():
        raise FileNotFoundError(f"Missing synthetic truth artifact: {truth_path}")
    artifacts = SyntheticArtifactPaths(
        data_path=data_path,
        truth_path=truth_path,
        data_sha256=sha256_file(data_path),
        truth_sha256=sha256_file(truth_path),
    )
    if args.model_variant == "bn":
        validate_frozen_bn_v2_artifacts(artifacts)
    return artifacts


def truth_content_fingerprint(path: Path) -> tuple[str, dict[str, tuple[float, float]]]:
    """Exact SHA-256 over all truth arrays except the derived float fields, plus their moments."""

    digest = hashlib.sha256()
    moments: dict[str, tuple[float, float]] = {}
    with np.load(path, allow_pickle=False) as data:
        for key in sorted(data.files):
            values = data[key]
            if key in FROZEN_SYNTHETIC_TRUTH_FLOAT_MOMENTS:
                as_float = values.astype(np.float64)
                moments[key] = (float(as_float.sum()), float(np.square(as_float).sum()))
                continue
            digest.update(key.encode())
            digest.update(values.dtype.str.encode())
            digest.update(repr(values.shape).encode())
            digest.update(np.ascontiguousarray(values).tobytes())
    return digest.hexdigest(), moments


def validate_frozen_bn_v2_artifacts(
    artifacts: SyntheticArtifactPaths,
    *,
    expected_data_sha256: str = FROZEN_SYNTHETIC_DATA_SHA256,
    expected_truth_content_sha256: str = FROZEN_SYNTHETIC_TRUTH_CONTENT_SHA256,
    expected_truth_float_moments: dict[str, tuple[float, float]] = FROZEN_SYNTHETIC_TRUTH_FLOAT_MOMENTS,
) -> None:
    if artifacts.data_sha256 != expected_data_sha256:
        raise RuntimeError(
            f"Frozen synthetic data SHA-256 mismatch for {artifacts.data_path}: "
            f"expected={expected_data_sha256}, actual={artifacts.data_sha256}"
        )
    content_sha256, moments = truth_content_fingerprint(artifacts.truth_path)
    if content_sha256 != expected_truth_content_sha256:
        raise RuntimeError(
            f"Frozen synthetic truth content mismatch for {artifacts.truth_path}: "
            f"expected={expected_truth_content_sha256}, actual={content_sha256}"
        )
    for key, expected in expected_truth_float_moments.items():
        if key not in moments or not np.allclose(
            moments[key], expected, rtol=FROZEN_SYNTHETIC_TRUTH_FLOAT_RTOL, atol=0.0
        ):
            raise RuntimeError(
                f"Frozen synthetic truth field {key!r} differs beyond float32 rounding in "
                f"{artifacts.truth_path}: expected moments={expected}, actual={moments.get(key)}"
            )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_config(args: argparse.Namespace, *, seed: int) -> TrainingConfig:
    return TrainingConfig(
        random_seed=seed,
        city=args.city,
        grid_cell_size=args.grid_cell_size,
        time_bin_size=args.time_bin_size,
        timesteps=args.timesteps,
        predict_ahead=args.predict_ahead,
        batch_size=args.batch_size,
        data_dir=args.data_dir,
        single_cell=False,
    )


def make_model(args: argparse.Namespace, sample_graph) -> STGraphBEAM:
    common = dict(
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
    )
    if args.model_variant == "bn":
        return STGraphBEAMBN(
            **common,
            concept_prior_std=args.concept_prior_std,
            latent_kl_weight=args.latent_kl_weight,
            concept_kl_weight=args.concept_kl_weight,
            edge_kl_weight=args.edge_kl_weight,
            edge_prior=args.edge_prior,
            parent_temperature=args.parent_temperature,
            sample_parents=bool(args.sample_parents),
            concept_free_bits=float(args.concept_free_bits),
            edge_free_bits=float(args.edge_free_bits),
        )
    return STGraphBEAM(**common)


def _clamped_fraction(value: object, *, default: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        parsed = default
    return min(max(parsed, 0.0), 1.0)


def bn_curriculum_factor(args: argparse.Namespace, epoch: int, *, parameter_kl: bool = False, final: bool = False) -> float:
    if final or str(getattr(args, "bn_curriculum", "none")) == "none":
        return 1.0
    start_attr = "bn_parameter_kl_start_fraction" if parameter_kl else "bn_kl_start_fraction"
    start = _clamped_fraction(getattr(args, start_attr, 1.0), default=1.0)
    deterministic_epochs = max(0, int(getattr(args, "bn_deterministic_epochs", 0)))
    anneal_epochs = max(0, int(getattr(args, "bn_anneal_epochs", 0)))
    if int(epoch) < deterministic_epochs:
        return start
    if anneal_epochs <= 0:
        return 1.0
    progress = min(max((int(epoch) - deterministic_epochs + 1) / float(anneal_epochs), 0.0), 1.0)
    smooth = 0.5 - 0.5 * math.cos(math.pi * progress)
    return start + (1.0 - start) * smooth


def apply_bn_curriculum(model: torch.nn.Module, args: argparse.Namespace, epoch: int, *, final: bool = False) -> None:
    if not hasattr(model, "latent_kl_weight"):
        return
    latent_factor = bn_curriculum_factor(args, epoch, final=final)
    parameter_factor = bn_curriculum_factor(args, epoch, parameter_kl=True, final=final)
    latent_weight = float(getattr(args, "latent_kl_weight", getattr(model, "latent_kl_weight", 0.0)))
    concept_arg = getattr(args, "concept_kl_weight", None)
    edge_arg = getattr(args, "edge_kl_weight", None)
    concept_weight = latent_weight if concept_arg is None else float(concept_arg)
    edge_weight = latent_weight if edge_arg is None else float(edge_arg)
    model.latent_kl_weight = latent_weight * latent_factor
    model.concept_kl_weight = concept_weight * latent_factor
    model.edge_kl_weight = edge_weight * latent_factor
    if hasattr(model, "kl_weight"):
        model.kl_weight = float(getattr(args, "kl_weight", getattr(model, "kl_weight", 0.0))) * parameter_factor
    if hasattr(model, "concept_free_bits"):
        model.concept_free_bits = max(0.0, float(getattr(args, "concept_free_bits", 0.0)))
    if hasattr(model, "edge_free_bits"):
        model.edge_free_bits = max(0.0, float(getattr(args, "edge_free_bits", 0.0)))

    deterministic_epochs = max(0, int(getattr(args, "bn_deterministic_epochs", 0)))
    deterministic = (
        str(getattr(args, "bn_curriculum", "none")) != "none"
        and not final
        and int(epoch) < deterministic_epochs
    )
    model.deterministic_latents = bool(deterministic)
    model.sample_parents = bool(getattr(args, "sample_parents", False)) and not bool(deterministic)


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
        "effective_deterministic_latents": bool(getattr(model, "deterministic_latents", False)),
    }


def metric_value(metrics: dict[str, float], name: str) -> float:
    if name == "nll":
        return metrics.get("conditional_nll", metrics["predictive_nll"])
    return metrics[name]


@torch.no_grad()
def evaluate_prediction_metrics(
    model,
    data_dl,
    device: torch.device,
    graph_kwargs: dict[str, object],
    *,
    gaussian_sigma: float,
    crps_samples: int = 0,
    crps_seed: int | None = None,
    posterior_predictive_samples: int = 0,
    posterior_predictive_seed: int | None = None,
) -> dict[str, float]:
    model.eval()
    pp_sample_count = int(posterior_predictive_samples)
    if pp_sample_count == 1 or pp_sample_count < 0:
        raise ValueError("posterior_predictive_samples must be 0 or at least 2")
    if pp_sample_count > 0 and not isinstance(model, STGraphBEAMBN):
        raise ValueError("posterior-predictive evaluation is available only for BN")
    if pp_sample_count > 0 and int(crps_samples) < 2:
        raise ValueError("final BN-v2 evaluation requires at least two CRPS samples")
    accumulator = MetricAccumulator(gaussian_sigma=gaussian_sigma)
    conditional_nll_sum = 0.0
    conditional_batch_mean_nll_sum = 0.0
    conditional_crps_sum = 0.0
    posterior_predictive_nll_sum = 0.0
    posterior_predictive_crps_sum = 0.0
    target_count = 0
    batch_count = 0
    for batch_index, batch in enumerate(data_dl):
        graph, y = batch_to_graph(batch, device, **graph_kwargs)
        output = model(graph)
        target = graph.target.reshape(output.prediction.shape)
        if pp_sample_count > 0:
            target = target.to(output.prediction.device, output.prediction.dtype)
        accumulator.update(output.prediction.reshape(y.shape).cpu(), target.reshape(y.shape).cpu())
        negative_log_prob = -output.distribution.log_prob(target)
        conditional_batch_mean_nll_sum += float(negative_log_prob.mean().item())
        if pp_sample_count > 0:
            conditional_nll_sum += float(negative_log_prob.sum().item())
            device_index = output.prediction.device.index
            fork_devices = []
            if output.prediction.device.type == "cuda":
                fork_devices.append(
                    torch.cuda.current_device()
                    if device_index is None
                    else device_index
                )
            with torch.random.fork_rng(
                devices=fork_devices,
                enabled=crps_seed is not None,
            ):
                if crps_seed is not None:
                    batch_seed = int(crps_seed) + batch_index
                    torch.random.default_generator.manual_seed(batch_seed)
                    if output.prediction.device.type == "cuda":
                        generator = torch.Generator(
                            device=output.prediction.device
                        ).manual_seed(batch_seed)
                        torch.cuda.set_rng_state(
                            generator.get_state(),
                            device=output.prediction.device,
                        )
                conditional_crps_sum += float(
                    predictive_distribution_crps(
                        output.distribution,
                        target,
                        sample_count=int(crps_samples),
                    )
                    .sum()
                    .item()
                )
        if pp_sample_count > 0:
            target_count += int(target.numel())
        batch_count += 1
        if pp_sample_count > 0:
            pp_metrics = model.posterior_predictive_metrics(
                graph,
                target,
                sample_count=pp_sample_count,
                seed=(
                    None
                    if posterior_predictive_seed is None
                    else int(posterior_predictive_seed) + batch_index
                ),
            )
            posterior_predictive_nll_sum += float(
                pp_metrics["posterior_predictive_nll"].sum().item()
            )
            posterior_predictive_crps_sum += float(
                pp_metrics["posterior_predictive_crps"].sum().item()
            )
    metrics = accumulator.compute().as_dict()
    if pp_sample_count == 0:
        metrics["predictive_nll"] = conditional_batch_mean_nll_sum / max(
            batch_count, 1
        )
        return metrics

    conditional_nll = conditional_nll_sum / max(target_count, 1)
    metrics["predictive_nll"] = conditional_nll
    metrics["conditional_nll"] = conditional_nll
    metrics["nll"] = conditional_nll
    if pp_sample_count > 0:
        conditional_crps = conditional_crps_sum / max(target_count, 1)
        metrics["predictive_crps"] = conditional_crps
        metrics["conditional_crps"] = conditional_crps
        metrics["crps"] = conditional_crps
    if pp_sample_count > 0:
        metrics["posterior_predictive_nll"] = posterior_predictive_nll_sum / max(
            target_count, 1
        )
        metrics["posterior_predictive_crps"] = posterior_predictive_crps_sum / max(
            target_count, 1
        )
        metrics["nll"] = metrics["posterior_predictive_nll"]
        metrics["crps"] = metrics["posterior_predictive_crps"]
    return metrics


def train_one_seed(args: argparse.Namespace, seed: int):
    set_seed(seed)
    config = make_config(args, seed=seed)
    config, matrix = load_data(config)
    test_dl, train_dl, valid_dl = create_dataloaders(matrix, config)
    train_demand = train_dl.dataset.m[:, 1 : 1 + config.d2 * config.d3].detach().float()
    gaussian_sigma = max(float(train_demand.std().item()), 1e-6)

    graph_args = argparse.Namespace(
        temporal_lags=args.temporal_lags,
        include_temporal_reverse_edges=args.include_temporal_reverse_edges,
        target_lag_feature_count=max(args.lag_residual_features, 1 if args.persistence_residual else 0),
        lag_residual_features=args.lag_residual_features,
        persistence_residual=args.persistence_residual,
    )
    graph_kwargs = graph_build_kwargs(graph_args, train_dl.dataset)
    device_name = args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    sample_graph, _ = batch_to_graph(next(iter(train_dl)), device, **graph_kwargs)
    model = make_model(args, sample_graph).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    best_state = deepcopy(model.state_dict())
    best_metric = math.inf
    best_epoch = -1
    stale = 0
    started = time.monotonic()
    for epoch in range(args.epochs):
        apply_bn_curriculum(model, args, epoch, final=False)
        model.train()
        epoch_loss = 0.0
        for batch in train_dl:
            graph, _ = batch_to_graph(batch, device, **graph_kwargs)
            optimizer.zero_grad(set_to_none=True)
            loss, _components = compute_training_loss(
                model,
                graph,
                loss_name=args.loss,
                hybrid_loss_weight=args.hybrid_loss_weight,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()

        valid_metrics = evaluate_prediction_metrics(
            model,
            valid_dl,
            device,
            graph_kwargs,
            gaussian_sigma=gaussian_sigma,
        )
        selected = metric_value(valid_metrics, args.early_stop_metric)
        print(
            f"seed={seed} epoch={epoch:03d} train_loss={epoch_loss / max(len(train_dl), 1):.4f} "
            f"val_mse={valid_metrics['mse']:.4f} val_mae={valid_metrics['mae']:.4f} "
            f"val_nll={valid_metrics['predictive_nll']:.4f} stale={stale}/{args.patience}",
            flush=True,
        )
        if selected < best_metric:
            best_metric = selected
            best_state = deepcopy(model.state_dict())
            best_epoch = epoch
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                break

    model.load_state_dict(best_state)
    apply_bn_curriculum(model, args, int(args.epochs), final=True)
    if args.model_variant == "bn":
        test_metrics = evaluate_prediction_metrics(
            model,
            test_dl,
            device,
            graph_kwargs,
            gaussian_sigma=gaussian_sigma,
            crps_samples=args.crps_samples,
            crps_seed=seed,
            posterior_predictive_samples=args.posterior_predictive_samples,
            posterior_predictive_seed=seed,
        )
    else:
        test_metrics = evaluate_prediction_metrics(
            model,
            test_dl,
            device,
            graph_kwargs,
            gaussian_sigma=gaussian_sigma,
        )
    return (
        model,
        test_metrics,
        {
            "config": config,
            "matrix": matrix,
            "test_dl": test_dl,
            "train_dl": train_dl,
            "valid_dl": valid_dl,
            "graph_kwargs": graph_kwargs,
            "device": device,
            "best_epoch": best_epoch,
            "best_valid_metric": best_metric,
            "elapsed_seconds": time.monotonic() - started,
        },
    )


def find_truth_path(args: argparse.Namespace, data_filename: str) -> Path:
    if args.truth_path is not None:
        return args.truth_path
    path = args.data_dir / data_filename
    return path.with_name(f"{path.stem}_truth.npz")


def target_times_for_batch(dataset, start: int, batch_size: int) -> np.ndarray:
    target_times = []
    required_offset = dataset.config.nof_input_timesteps + dataset.config.predict_ahead + 1
    for pos in range(start, start + batch_size):
        local_start = int(dataset.usable_indices[pos])
        target_local = local_start + required_offset
        target_times.append(int(dataset.m[target_local, 0].item()))
    return np.asarray(target_times, dtype=np.int64)


def pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3:
        return 0.0
    x = x[mask]
    y = y[mask]
    if float(np.std(x)) <= 1e-12 or float(np.std(y)) <= 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


@torch.no_grad()
def estimate_epistemic_std(
    model: STGraphBEAM,
    graph,
    output,
    *,
    method: str,
    sample_count: int,
) -> torch.Tensor:
    analytic_std = torch.sqrt(output.epistemic.clamp_min(0.0))
    if method == "analytic_head" or sample_count < 2:
        return analytic_std

    if hasattr(model, "posterior_predictive_components"):
        components = model.posterior_predictive_components(graph, sample_count=sample_count)
        mc_std = torch.sqrt(components["full_epistemic"].clamp_min(0.0))
        if method == "mc_posterior":
            return mc_std
        if method == "hybrid":
            return torch.sqrt(analytic_std.square() + mc_std.square())

    predictions = []
    with model.posterior_sampling(True):
        for _ in range(max(2, int(sample_count))):
            predictions.append(model(graph).prediction.detach())
    mc_std = torch.stack(predictions, dim=0).std(dim=0, unbiased=False)
    if method == "mc_posterior":
        return mc_std
    if method == "hybrid":
        return torch.sqrt(analytic_std.square() + mc_std.square())
    raise ValueError(f"Unsupported epistemic_method: {method!r}")


def align_concepts(learned_z: np.ndarray, planted: np.ndarray) -> tuple[list[tuple[int, int, float]], np.ndarray]:
    corr = np.zeros((learned_z.shape[1], planted.shape[1]), dtype=np.float64)
    for learned_idx in range(learned_z.shape[1]):
        for planted_idx in range(planted.shape[1]):
            corr[learned_idx, planted_idx] = pearson_corr(learned_z[:, learned_idx], planted[:, planted_idx])

    pairs = []
    used_learned: set[int] = set()
    used_planted: set[int] = set()
    candidates = [
        (abs(corr[learned_idx, planted_idx]), learned_idx, planted_idx)
        for learned_idx in range(corr.shape[0])
        for planted_idx in range(corr.shape[1])
    ]
    for _score, learned_idx, planted_idx in sorted(candidates, reverse=True):
        if learned_idx in used_learned or planted_idx in used_planted:
            continue
        pairs.append((learned_idx, planted_idx, float(corr[learned_idx, planted_idx])))
        used_learned.add(learned_idx)
        used_planted.add(planted_idx)
        if len(used_planted) == planted.shape[1]:
            break
    return sorted(pairs, key=lambda item: item[1]), corr


def neighbor_cells(cell: int, rows: int, cols: int) -> set[int]:
    row, col = divmod(int(cell), cols)
    out = set()
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        rr, cc = row + dr, col + dc
        if 0 <= rr < rows and 0 <= cc < cols:
            out.add(rr * cols + cc)
    return out


def oracle_hit(
    planted_idx: int,
    source_cell: int,
    source_time: int,
    target_cell: int,
    last_time: int,
    truth: dict[str, np.ndarray],
) -> bool:
    if source_time != last_time:
        return False
    rows, cols = truth["event_zone"].shape
    if planted_idx == 0:
        return source_cell == target_cell
    if planted_idx == 1:
        return source_cell in neighbor_cells(target_cell, rows, cols)
    if planted_idx == 2:
        return bool(truth["event_zone"].reshape(-1)[source_cell] > 0.5)
    if planted_idx == 3:
        corridor = truth["corridor_map"].reshape(-1)
        return bool(corridor[source_cell] >= np.quantile(corridor, 0.75))
    if planted_idx == 4:
        return source_cell == target_cell
    return False


@torch.no_grad()
def collect_outputs(
    model,
    data_dl,
    device: torch.device,
    graph_kwargs: dict[str, object],
    truth_npz,
    *,
    epistemic_method: str,
    epistemic_samples: int,
) -> dict[str, np.ndarray]:
    model.eval()
    dataset = data_dl.dataset
    rows = int(dataset.config.d2)
    cols = int(dataset.config.d3)
    cells = rows * cols
    learned_z = []
    learned_contrib = []
    planted_concepts = []
    planted_effects = []
    pred = []
    target = []
    true_aleatoric = []
    pred_aleatoric = []
    pred_epistemic = []
    evidence_rows = []
    target_cell_rows = []
    target_time_rows = []
    bn_parent_entropy = []
    bn_parent_effective_count = []
    bn_parent_max_probability = []
    bn_concept_posterior_scale = []
    bn_concept_kl = []
    bn_edge_kl = []
    bn_parent_edge_type_max_probability = []

    seen = 0
    for batch in data_dl:
        graph, y = batch_to_graph(batch, device, **graph_kwargs)
        output = model(graph)
        batch_size = int(y.shape[0])
        target_times = target_times_for_batch(dataset, seen, batch_size)
        target_cells = np.tile(np.arange(cells, dtype=np.int64), batch_size)
        target_time_repeated = np.repeat(target_times, cells)

        z = output.concept_z.detach().cpu().numpy()
        contrib = output.concept_contributions[:, :, 0].detach().cpu().numpy()
        learned_z.append(z)
        learned_contrib.append(contrib)
        planted_concepts.append(truth_npz["concepts"][target_time_repeated, target_cells // cols, target_cells % cols])
        planted_effects.append(truth_npz["effects"][target_time_repeated, target_cells // cols, target_cells % cols])
        true_aleatoric.append(truth_npz["aleatoric_std"][target_time_repeated, target_cells // cols, target_cells % cols])
        pred_aleatoric.append(torch.sqrt(output.aleatoric.clamp_min(0.0)).detach().cpu().numpy())
        pred_epistemic.append(
            estimate_epistemic_std(
                model,
                graph,
                output,
                method=epistemic_method,
                sample_count=epistemic_samples,
            )
            .detach()
            .cpu()
            .numpy()
        )
        pred.append(output.prediction.detach().cpu().numpy())
        target.append(graph.target.reshape(output.prediction.shape).detach().cpu().numpy())
        target_cell_rows.append(target_cells.copy())
        target_time_rows.append(target_time_repeated.copy())

        if output.parent_entropy is not None:
            bn_parent_entropy.append(output.parent_entropy.detach().cpu().numpy())
        if output.parent_effective_count is not None:
            bn_parent_effective_count.append(output.parent_effective_count.detach().cpu().numpy())
        if output.parent_max_probability is not None:
            bn_parent_max_probability.append(output.parent_max_probability.detach().cpu().numpy())
        if output.concept_posterior_scale is not None:
            bn_concept_posterior_scale.append(output.concept_posterior_scale.detach().cpu().numpy())
        if output.concept_kl is not None:
            bn_concept_kl.append(float(output.concept_kl.detach().cpu().item()))
        if output.edge_kl is not None:
            bn_edge_kl.append(float(output.edge_kl.detach().cpu().item()))
        if output.parent_edge_type_probability is not None:
            bn_parent_edge_type_max_probability.append(
                output.parent_edge_type_probability.detach().amax(dim=-1).cpu().numpy()
            )

        source_nodes = output.evidence_edge_index[0].detach().cpu().numpy()
        local_targets = output.evidence_edge_index[1].detach().cpu().numpy()
        alpha = output.evidence_alpha.detach().cpu().numpy()
        source_cells = graph.cell_index[source_nodes].detach().cpu().numpy()
        source_times = graph.time_index[source_nodes].detach().cpu().numpy()
        local_target_cells = local_targets % cells
        last_time = dataset.config.nof_input_timesteps - 1
        for row_idx in range(alpha.shape[0]):
            for planted_idx in range(len(PLANTED_CONCEPTS)):
                evidence_rows.append(
                    (
                        int(local_targets[row_idx]) + seen * cells,
                        planted_idx,
                        int(source_cells[row_idx]),
                        int(source_times[row_idx]),
                        int(local_target_cells[row_idx]),
                        int(
                            oracle_hit(
                                planted_idx,
                                int(source_cells[row_idx]),
                                int(source_times[row_idx]),
                                int(local_target_cells[row_idx]),
                                last_time,
                                truth_npz,
                            )
                        ),
                        alpha[row_idx].copy(),
                    )
                )
        seen += batch_size

    collected = {
        "learned_z": np.concatenate(learned_z, axis=0),
        "learned_contrib": np.concatenate(learned_contrib, axis=0),
        "planted_concepts": np.concatenate(planted_concepts, axis=0),
        "planted_effects": np.concatenate(planted_effects, axis=0),
        "prediction": np.concatenate(pred, axis=0),
        "target": np.concatenate(target, axis=0),
        "true_aleatoric": np.concatenate(true_aleatoric, axis=0),
        "pred_aleatoric": np.concatenate(pred_aleatoric, axis=0),
        "pred_epistemic": np.concatenate(pred_epistemic, axis=0),
        "evidence_rows": np.asarray(evidence_rows, dtype=object),
        "target_cells": np.concatenate(target_cell_rows, axis=0),
        "target_times": np.concatenate(target_time_rows, axis=0),
        "rows": np.asarray(rows, dtype=np.int64),
        "cols": np.asarray(cols, dtype=np.int64),
    }
    if bn_parent_entropy:
        collected["bn_parent_entropy"] = np.concatenate(bn_parent_entropy, axis=0)
    if bn_parent_effective_count:
        collected["bn_parent_effective_count"] = np.concatenate(bn_parent_effective_count, axis=0)
    if bn_parent_max_probability:
        collected["bn_parent_max_probability"] = np.concatenate(bn_parent_max_probability, axis=0)
    if bn_concept_posterior_scale:
        collected["bn_concept_posterior_scale"] = np.concatenate(bn_concept_posterior_scale, axis=0)
    if bn_concept_kl:
        collected["bn_concept_kl"] = np.asarray(bn_concept_kl, dtype=np.float64)
    if bn_edge_kl:
        collected["bn_edge_kl"] = np.asarray(bn_edge_kl, dtype=np.float64)
    if bn_parent_edge_type_max_probability:
        collected["bn_parent_edge_type_max_probability"] = np.concatenate(
            bn_parent_edge_type_max_probability,
            axis=0,
        )
    return collected


@torch.no_grad()
def mean_epistemic_with_event_shift(
    model,
    data_dl,
    device: torch.device,
    graph_kwargs: dict[str, object],
    *,
    raw_event_value: float,
    epistemic_method: str,
    epistemic_samples: int,
) -> float:
    model.eval()
    dataset = data_dl.dataset
    event_feature_idx = 3
    mean = float(dataset.means[2 + event_feature_idx])
    std = max(float(dataset.stds[2 + event_feature_idx]), 1e-6)
    normalized_event = (raw_event_value - mean) / std
    values = []
    for batch in data_dl:
        inputs, y = batch
        x_demand, x_supply, x_add = inputs[:3]
        x_add = x_add.clone()
        x_add[:, event_feature_idx] = normalized_event
        shifted_inputs = (x_demand, x_supply, x_add, *inputs[3:])
        shifted_batch = (shifted_inputs, y)
        graph, _ = batch_to_graph(shifted_batch, device, **graph_kwargs)
        output = model(graph)
        values.append(
            estimate_epistemic_std(
                model,
                graph,
                output,
                method=epistemic_method,
                sample_count=epistemic_samples,
            )
            .mean()
            .item()
        )
    return float(np.mean(values)) if values else 0.0


def evidence_metrics(
    evidence_rows: np.ndarray,
    alignment: list[tuple[int, int, float]],
    planted_concepts: np.ndarray,
    *,
    active_threshold: float,
) -> dict[str, float]:
    rows_by_target_concept: dict[tuple[int, int], list[tuple[int, np.ndarray]]] = {}
    for row in evidence_rows:
        target_id, planted_idx, _source_cell, _source_time, _target_cell, hit, alpha = row
        rows_by_target_concept.setdefault((int(target_id), int(planted_idx)), []).append((int(hit), alpha))

    learned_for_planted = {planted_idx: learned_idx for learned_idx, planted_idx, _corr in alignment}
    mass = {}
    top1 = {}
    random_hit = {}
    for planted_idx in range(len(PLANTED_CONCEPTS)):
        learned_idx = learned_for_planted.get(planted_idx)
        if learned_idx is None:
            mass[planted_idx] = 0.0
            top1[planted_idx] = 0.0
            random_hit[planted_idx] = 0.0
            continue
        mass_values = []
        top_hits = []
        random_values = []
        for (target_id, target_planted_idx), rows in rows_by_target_concept.items():
            if target_planted_idx != planted_idx:
                continue
            if float(planted_concepts[int(target_id), planted_idx]) < active_threshold:
                continue
            hits = np.asarray([hit for hit, _alpha in rows], dtype=bool)
            if not bool(hits.any()):
                continue
            random_values.append(float(hits.mean()))
            weights = np.asarray([alpha[learned_idx] for _hit, alpha in rows], dtype=np.float64)
            mass_values.append(float(weights[hits].sum()))
            top_hits.append(float(hits[int(np.argmax(weights))]) if weights.size else 0.0)
        mass[planted_idx] = float(np.mean(mass_values)) if mass_values else 0.0
        top1[planted_idx] = float(np.mean(top_hits)) if top_hits else 0.0
        random_hit[planted_idx] = float(np.mean(random_values)) if random_values else 0.0

    out = {}
    for planted_idx, name in enumerate(PLANTED_CONCEPTS):
        out[f"evidence_mass_{name}"] = mass[planted_idx]
        out[f"evidence_top1_{name}"] = top1[planted_idx]
        out[f"evidence_random_{name}"] = random_hit[planted_idx]
        out[f"evidence_mass_lift_{name}"] = mass[planted_idx] - random_hit[planted_idx]
        out[f"evidence_top1_lift_{name}"] = top1[planted_idx] - random_hit[planted_idx]
    out["evidence_mass_mean"] = float(np.mean(list(mass.values())))
    out["evidence_top1_mean"] = float(np.mean(list(top1.values())))
    out["evidence_random_mean"] = float(np.mean(list(random_hit.values())))
    out["evidence_mass_lift_mean"] = out["evidence_mass_mean"] - out["evidence_random_mean"]
    out["evidence_top1_lift_mean"] = out["evidence_top1_mean"] - out["evidence_random_mean"]
    return out


def recovery_metrics(
    collected: dict[str, np.ndarray],
    ood_epistemic_mean: float,
    *,
    evidence_active_threshold: float,
) -> tuple[dict[str, float], list[tuple[int, int, float]], np.ndarray]:
    alignment, corr_matrix = align_concepts(collected["learned_z"], collected["planted_concepts"])
    metrics = {}
    concept_corrs = []
    effect_corrs = []
    for learned_idx, planted_idx, corr in alignment:
        name = PLANTED_CONCEPTS[planted_idx]
        effect_corr = pearson_corr(collected["learned_contrib"][:, learned_idx], collected["planted_effects"][:, planted_idx])
        metrics[f"concept_corr_{name}"] = corr
        metrics[f"concept_abs_corr_{name}"] = abs(corr)
        metrics[f"effect_corr_{name}"] = effect_corr
        metrics[f"effect_abs_corr_{name}"] = abs(effect_corr)
        metrics[f"matched_learned_concept_{name}"] = float(learned_idx)
        concept_corrs.append(abs(corr))
        effect_corrs.append(abs(effect_corr))

    pred_std = collected["pred_aleatoric"]
    true_std = collected["true_aleatoric"]
    pred = collected["prediction"]
    target = collected["target"]
    metrics["concept_abs_corr_mean"] = float(np.mean(concept_corrs)) if concept_corrs else 0.0
    metrics["effect_abs_corr_mean"] = float(np.mean(effect_corrs)) if effect_corrs else 0.0
    metrics["aleatoric_corr"] = pearson_corr(pred_std, true_std)
    metrics["coverage90_normal_approx"] = float(np.mean(np.abs(target - pred) <= 1.645 * pred_std))
    metrics["coverage95_normal_approx"] = float(np.mean(np.abs(target - pred) <= 1.960 * pred_std))
    id_epistemic = float(np.mean(collected["pred_epistemic"]))
    metrics["epistemic_id_mean"] = id_epistemic
    metrics["epistemic_ood_mean"] = ood_epistemic_mean
    metrics["epistemic_ood_ratio"] = ood_epistemic_mean / max(id_epistemic, 1e-12)
    optional_mean_metrics = (
        "bn_parent_entropy",
        "bn_parent_effective_count",
        "bn_parent_max_probability",
        "bn_concept_posterior_scale",
        "bn_concept_kl",
        "bn_edge_kl",
        "bn_parent_edge_type_max_probability",
    )
    for key in optional_mean_metrics:
        if key in collected:
            metrics[f"{key}_mean"] = float(np.mean(collected[key]))
    metrics.update(
        evidence_metrics(
            collected["evidence_rows"],
            alignment,
            collected["planted_concepts"],
            active_threshold=evidence_active_threshold,
        )
    )
    return metrics, alignment, corr_matrix


def append_result(path: Path, row: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(row.keys())
    rows: list[dict[str, object]] = []
    replaced = False
    if str(row.get("run_label", "")):
        key_fields = (
            "model_variant",
            "run_label",
            "num_concepts",
            "timesteps",
            "seed",
            "latent_kl_weight",
            "concept_kl_weight",
            "edge_kl_weight",
            "concept_prior_std",
            "edge_prior",
            "parent_temperature",
            "sample_parents",
        )
    else:
        key_fields = ("model_variant", "num_concepts", "timesteps", "seed")

    def key_value(data: dict[str, object], key: str) -> str:
        value = data.get(key, "")
        if value is None:
            return ""
        return str(value)

    if path.exists():
        with path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            existing_fields = list(reader.fieldnames or [])
            fieldnames = existing_fields + [key for key in fieldnames if key not in existing_fields]
            for existing_row in reader:
                if all(key_value(existing_row, key) == key_value(row, key) for key in key_fields):
                    rows.append(row)
                    replaced = True
                else:
                    rows.append(existing_row)
    if not replaced:
        rows.append(row)

    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for output_row in rows:
            writer.writerow(output_row)


def format_mean_std(rows: list[dict[str, float]], key: str, precision: int = 3) -> str:
    values = np.asarray([float(row[key]) for row in rows], dtype=np.float64)
    return f"{values.mean():.{precision}f} $\\pm$ {values.std(ddof=1 if len(values) > 1 else 0):.{precision}f}"


def format_predictive_nll(rows: list[dict[str, float]], precision: int = 3) -> str:
    def score(row: dict[str, float]) -> float:
        if (
            str(row.get("model_variant", "")).lower() == "bn"
            and "posterior_predictive_nll" in row
        ):
            return float(row["nll"])
        if "predictive_nll" in row:
            return float(row["predictive_nll"])
        return float(row["nll"])

    values = np.asarray(
        [score(row) for row in rows],
        dtype=np.float64,
    )
    return f"{values.mean():.{precision}f} $\\pm$ {values.std(ddof=1 if len(values) > 1 else 0):.{precision}f}"


def write_latex_table(path: Path, rows: list[dict[str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "% Auto-generated by scripts/evaluate_synthetic_st_explainability.py.",
        "\\begin{table}[t]",
        "  \\centering",
        "  \\caption{Synthetic explainability results for ST-GraphBEAM. Values are mean $\\pm$ sample standard deviation over seeds. Source metrics are evaluated only where the planted concept is active and reachable in the target-specific source set.}",
        "  \\label{tab:synthetic-explainability-results}",
        "  \\small",
        "  \\begin{tabular}{lr}",
        "    \\toprule",
        "    Metric & Value \\\\",
        "    \\midrule",
        f"    $R^2$ & {format_mean_std(rows, 'r2')} \\\\",
        f"    MAE & {format_mean_std(rows, 'mae')} \\\\",
        f"    Predictive NLL & {format_predictive_nll(rows)} \\\\",
        f"    Mean $|\\rho(z,c)|$ & {format_mean_std(rows, 'concept_abs_corr_mean')} \\\\",
        f"    Mean $|\\rho(g,\\phi)|$ & {format_mean_std(rows, 'effect_abs_corr_mean')} \\\\",
        f"    Attribution mass & {format_mean_std(rows, 'evidence_mass_mean')} \\\\",
        f"    Top-1 source localization & {format_mean_std(rows, 'evidence_top1_mean')} \\\\",
        f"    Aleatoric corr. & {format_mean_std(rows, 'aleatoric_corr')} \\\\",
        f"    95\\% coverage & {format_mean_std(rows, 'coverage95_normal_approx')} \\\\",
        f"    Event-feature epi. ratio (MC) & {format_mean_std(rows, 'epistemic_ood_ratio')} \\\\",
        "    \\bottomrule",
        "  \\end{tabular}",
        "\\end{table}",
        "",
    ]
    path.write_text("\n".join(lines))


def _csv_value(value: object) -> object:
    if value is None:
        return ""
    return value


def run_metadata(args: argparse.Namespace) -> dict[str, object]:
    metadata = {
        "run_label": args.run_label,
        "synthetic_steps": float(args.synthetic_steps),
        "synthetic_rows": float(args.synthetic_rows),
        "synthetic_cols": float(args.synthetic_cols),
        "synthetic_seed": float(args.synthetic_seed),
        "synthetic_difficulty": args.synthetic_difficulty,
        "epochs": float(args.epochs),
        "patience": float(args.patience),
        "batch_size": float(args.batch_size),
        "learning_rate": float(args.learning_rate),
        "weight_decay": float(args.weight_decay),
        "hidden_channels": float(args.hidden_channels),
        "gnn_layers": float(args.gnn_layers),
        "effect_hidden_channels": float(args.effect_hidden_channels),
        "effect_layers": float(args.effect_layers),
        "loss": args.loss,
        "hybrid_loss_weight": float(args.hybrid_loss_weight),
        "early_stop_metric": args.early_stop_metric,
        "distribution": args.distribution,
        "kl_weight": float(args.kl_weight),
        "prior_std": float(args.prior_std),
        "latent_kl_weight": float(args.latent_kl_weight),
        "concept_kl_weight": _csv_value(args.concept_kl_weight),
        "edge_kl_weight": _csv_value(args.edge_kl_weight),
        "concept_prior_std": float(args.concept_prior_std),
        "edge_prior": args.edge_prior,
        "parent_temperature": float(args.parent_temperature),
        "sample_parents": bool(args.sample_parents),
        "concept_free_bits": float(args.concept_free_bits),
        "edge_free_bits": float(args.edge_free_bits),
        "bn_curriculum": args.bn_curriculum,
        "bn_deterministic_epochs": float(args.bn_deterministic_epochs),
        "bn_anneal_epochs": float(args.bn_anneal_epochs),
        "bn_kl_start_fraction": float(args.bn_kl_start_fraction),
        "bn_parameter_kl_start_fraction": float(args.bn_parameter_kl_start_fraction),
        "dropout": float(args.dropout),
        "ood_event_intensity": float(args.ood_event_intensity),
        "evidence_active_threshold": float(args.evidence_active_threshold),
    }
    if args.model_variant == "bn":
        metadata.update(
            {
                "crps_samples": float(args.crps_samples),
                "posterior_predictive_samples": float(
                    args.posterior_predictive_samples
                ),
            }
        )
    return metadata


def safe_token(value: object) -> str:
    token = str(value) if str(value) else "default"
    return "".join(ch if ch.isalnum() or ch in {"-", "_", "."} else "_" for ch in token)


def normalized_checkpoint_args(
    args: argparse.Namespace,
    *,
    seed: int,
    artifacts: SyntheticArtifactPaths,
) -> dict[str, object]:
    def normalize(value: object) -> object:
        if isinstance(value, Path):
            return str(value.resolve())
        if isinstance(value, (list, tuple)):
            return [normalize(item) for item in value]
        if isinstance(value, dict):
            return {str(key): normalize(item) for key, item in value.items()}
        return value

    normalized = {key: normalize(value) for key, value in vars(args).items()}
    normalized["seeds"] = [int(seed)]
    normalized["seed"] = int(seed)
    normalized["data_path"] = str(artifacts.data_path.resolve())
    normalized["truth_path"] = str(artifacts.truth_path.resolve())
    return normalized


def config_sha256(params: dict[str, object]) -> str:
    payload = json.dumps(
        params,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def bn_v2_artifact_metadata(
    model: torch.nn.Module,
    args: argparse.Namespace,
    *,
    seed: int,
    artifacts: SyntheticArtifactPaths,
) -> dict[str, object]:
    bn_variant = str(args.model_variant).lower() == "bn"
    bn_model = isinstance(model, STGraphBEAMBN)
    if bn_variant != bn_model:
        raise RuntimeError(
            "model_variant and instantiated model disagree about BN-v2 semantics"
        )
    if not bn_variant:
        return {}
    semantics_version = int(model.SEMANTICS_VERSION)
    if semantics_version != BN_V2_SEMANTICS_VERSION:
        raise RuntimeError(
            "BN-v2 artifact writer requires semantics version "
            f"{BN_V2_SEMANTICS_VERSION}, got {semantics_version}"
        )
    posterior_samples = int(args.posterior_predictive_samples)
    if posterior_samples < 2:
        raise ValueError(
            "BN-v2 artifacts require at least two posterior-predictive samples"
        )
    checkpoint_args = normalized_checkpoint_args(
        args,
        seed=seed,
        artifacts=artifacts,
    )
    return {
        "artifact_schema": BN_V2_ARTIFACT_SCHEMA,
        "bn_semantics_version": semantics_version,
        "model_variant": "bn",
        "model_class": type(model).__name__,
        "seed": int(seed),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "config_sha256": config_sha256(checkpoint_args),
        "data_path": str(artifacts.data_path.resolve()),
        "data_sha256": artifacts.data_sha256,
        "truth_path": str(artifacts.truth_path.resolve()),
        "truth_sha256": artifacts.truth_sha256,
        "parent_temperature": float(args.parent_temperature),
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
        "early_stop_score_field": "conditional_nll",
        "posterior_predictive_estimator": "shared_mc_logmeanexp_u_statistic",
        "marginal_nll_field": "nll",
        "marginal_crps_field": "crps",
        "posterior_predictive_nll_alias": "posterior_predictive_nll",
        "posterior_predictive_crps_alias": "posterior_predictive_crps",
        "total_variance_estimator": (
            "mc_expected_conditional_plus_unbiased_joint_conditional_mean_variance"
        ),
        "posterior_predictive_samples": posterior_samples,
    }


def validate_bn_v2_checkpoint(checkpoint: object) -> dict[str, object]:
    if not isinstance(checkpoint, dict):
        raise RuntimeError("BN-v2 checkpoint payload must be a mapping")
    state = checkpoint.get("state_dict")
    if not isinstance(state, dict):
        raise RuntimeError("BN-v2 checkpoint requires the state_dict key")
    expected_metadata = {
        "artifact_schema": BN_V2_ARTIFACT_SCHEMA,
        "bn_semantics_version": BN_V2_SEMANTICS_VERSION,
        "model_variant": "bn",
        "model_class": "STGraphBEAMBN",
        "float32_matmul_precision": "high",
        "parent_temperature_active": True,
        "parent_temperature_role": "categorical_posterior",
        "gumbel_relaxation_temperature": 1.0,
        "nll_estimator": "posterior_predictive_shared_mc_logmeanexp",
        "crps_estimator": "posterior_predictive_shared_mc_u_statistic",
        "conditional_nll_field": "conditional_nll",
        "conditional_crps_field": "conditional_crps",
        "validation_nll_estimator": "deterministic_latent_mean_conditional",
        "early_stop_score_field": "conditional_nll",
        "posterior_predictive_estimator": "shared_mc_logmeanexp_u_statistic",
        "marginal_nll_field": "nll",
        "marginal_crps_field": "crps",
        "posterior_predictive_nll_alias": "posterior_predictive_nll",
        "posterior_predictive_crps_alias": "posterior_predictive_crps",
        "total_variance_estimator": (
            "mc_expected_conditional_plus_unbiased_joint_conditional_mean_variance"
        ),
    }
    for key, expected in expected_metadata.items():
        if checkpoint.get(key) != expected:
            raise RuntimeError(
                f"BN-v2 checkpoint has {key}={checkpoint.get(key)!r}; expected {expected!r}"
            )
    state_version = state.get("_bn_semantics_version")
    if (
        state_version is None
        or int(torch.as_tensor(state_version).item()) != BN_V2_SEMANTICS_VERSION
    ):
        raise RuntimeError("Checkpoint state is not BN semantics v2")

    params = checkpoint.get("args")
    if not isinstance(params, dict):
        raise RuntimeError("BN-v2 checkpoint requires a complete args mapping")
    if config_sha256(params) != checkpoint.get("config_sha256"):
        raise RuntimeError("BN-v2 checkpoint config hash does not match its arguments")
    seed = int(checkpoint.get("seed", -1))
    if int(params.get("seed", -2)) != seed or params.get("seeds") != [seed]:
        raise RuntimeError("BN-v2 checkpoint seed metadata is inconsistent")
    if str(params.get("model_variant", "")).lower() != "bn":
        raise RuntimeError("BN-v2 checkpoint arguments are not model_variant=bn")
    if str(params.get("early_stop_metric", "")) != "nll":
        raise RuntimeError("BN-v2 checkpoint arguments do not use NLL early stopping")
    posterior_samples = int(checkpoint.get("posterior_predictive_samples", 0))
    if (
        posterior_samples < 2
        or int(params.get("posterior_predictive_samples", 0)) != posterior_samples
    ):
        raise RuntimeError("BN-v2 checkpoint has invalid posterior-predictive samples")
    parent_temperature = float(checkpoint.get("parent_temperature", float("nan")))
    if (
        not math.isfinite(parent_temperature)
        or parent_temperature <= 0.0
        or not math.isclose(
            float(params.get("parent_temperature", float("nan"))),
            parent_temperature,
            rel_tol=0.0,
            abs_tol=0.0,
        )
    ):
        raise RuntimeError(
            "BN-v2 checkpoint parent-temperature metadata is inconsistent"
        )

    for label in ("data", "truth"):
        path = Path(str(checkpoint.get(f"{label}_path", ""))).resolve()
        params_path = Path(str(params.get(f"{label}_path", ""))).resolve()
        expected_hash = str(checkpoint.get(f"{label}_sha256", ""))
        if path != params_path:
            raise RuntimeError(f"BN-v2 checkpoint {label} paths are inconsistent")
        if not path.is_file() or sha256_file(path) != expected_hash:
            raise RuntimeError(f"BN-v2 checkpoint {label} artifact hash mismatch")

    final_metrics = checkpoint.get("final_metrics")
    if not isinstance(final_metrics, dict):
        raise RuntimeError("BN-v2 checkpoint requires final_metrics")
    for canonical, alias, conditional in (
        ("nll", "posterior_predictive_nll", "conditional_nll"),
        ("crps", "posterior_predictive_crps", "conditional_crps"),
    ):
        values = [final_metrics.get(key) for key in (canonical, alias, conditional)]
        if any(value is None or not math.isfinite(float(value)) for value in values):
            raise RuntimeError(
                f"BN-v2 checkpoint lacks finite {canonical} score fields"
            )
        if not math.isclose(
            float(values[0]), float(values[1]), rel_tol=1e-9, abs_tol=1e-9
        ):
            raise RuntimeError(
                f"BN-v2 checkpoint canonical {canonical} is not posterior-predictive"
            )
    return checkpoint


def load_bn_v2_checkpoint(path: Path) -> dict[str, object]:
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")
    return validate_bn_v2_checkpoint(checkpoint)


def checkpoint_output_path(
    args: argparse.Namespace,
    *,
    seed: int,
) -> Path | None:
    if args.checkpoint_path is not None:
        path = args.checkpoint_path
    elif args.checkpoint_dir is not None:
        run_label = safe_token(args.run_label)
        path = (
            args.checkpoint_dir
            / f"{safe_token(args.model_variant)}_{run_label}_seed{seed}.pt"
        )
    else:
        return None
    return path.resolve() if args.model_variant == "bn" else path


def save_checkpoint(
    *,
    model,
    args: argparse.Namespace,
    seed: int,
    row: dict[str, object],
    artifacts: SyntheticArtifactPaths | None,
) -> dict[str, object]:
    path = checkpoint_output_path(args, seed=seed)
    if path is None:
        return {}
    path.parent.mkdir(parents=True, exist_ok=True)
    if args.model_variant != "bn":
        legacy_args = {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
            if key
            not in {
                "checkpoint_path",
                "crps_samples",
                "posterior_predictive_samples",
            }
        }
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "row": row,
                "args": legacy_args,
            },
            path,
        )
        return {"checkpoint_path": str(path)}
    if artifacts is None:
        raise RuntimeError("BN-v2 checkpoint writing requires frozen artifacts")
    checkpoint_args = normalized_checkpoint_args(
        args,
        seed=seed,
        artifacts=artifacts,
    )
    artifact_metadata = bn_v2_artifact_metadata(
        model,
        args,
        seed=seed,
        artifacts=artifacts,
    )
    final_metrics = {**row, **artifact_metadata}
    payload = {
        "state_dict": model.state_dict(),
        "args": checkpoint_args,
        "row": final_metrics,
        "best_epoch": int(row["best_epoch"]),
        "best_valid_metric": float(row["best_valid_metric"]),
        "final_metrics": final_metrics,
        **artifact_metadata,
    }
    if artifact_metadata:
        validate_bn_v2_checkpoint(payload)
    temporary_path = path.with_suffix(f"{path.suffix}.tmp")
    torch.save(payload, temporary_path)
    if artifact_metadata:
        load_bn_v2_checkpoint(temporary_path)
    temporary_path.replace(path)
    return {
        **artifact_metadata,
        "checkpoint_path": str(path),
        "checkpoint_sha256": sha256_file(path),
    }


def binned_curve(
    x: np.ndarray, y: np.ndarray, bins: int = 18
) -> tuple[np.ndarray, np.ndarray]:
    quantiles = np.unique(np.quantile(x, np.linspace(0.0, 1.0, bins + 1)))
    if quantiles.size < 3:
        return np.asarray([]), np.asarray([])
    xs = []
    ys = []
    for lo, hi in zip(quantiles[:-1], quantiles[1:]):
        mask = (x >= lo) & (x <= hi)
        if mask.sum() < 5:
            continue
        xs.append(float(np.mean(x[mask])))
        ys.append(float(np.mean(y[mask])))
    return np.asarray(xs), np.asarray(ys)


def standardize(values: np.ndarray) -> np.ndarray:
    std = float(np.std(values))
    if std <= 1e-12:
        return values * 0.0
    return (values - float(np.mean(values))) / std


def _pretty_concept(name: str) -> str:
    return name.replace("_", " ")


def _flat(values: np.ndarray) -> np.ndarray:
    return np.asarray(values).reshape(-1)


def _select_explanation_target(collected: dict[str, np.ndarray]) -> int:
    target = _flat(collected["target"]).astype(np.float64)
    pred = _flat(collected["prediction"]).astype(np.float64)
    event = np.asarray(collected["planted_concepts"])[:, 2].astype(np.float64)
    finite = np.isfinite(target) & np.isfinite(pred) & np.isfinite(event)
    if not bool(finite.any()):
        return 0

    score = np.full(target.shape, -np.inf, dtype=np.float64)
    event_centered = standardize(event[finite])
    demand_centered = standardize(target[finite])
    abs_error = np.abs(pred[finite] - target[finite])
    error_centered = standardize(abs_error)
    score[finite] = 1.25 * event_centered + 0.75 * demand_centered - 0.25 * error_centered
    return int(np.argmax(score))


def _evidence_grid(
    collected: dict[str, np.ndarray],
    *,
    target_id: int,
    planted_idx: int,
    learned_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    rows = int(np.asarray(collected["rows"]).item())
    cols = int(np.asarray(collected["cols"]).item())
    weights = np.zeros((rows, cols), dtype=np.float64)
    oracle = np.zeros((rows, cols), dtype=bool)

    for row in collected["evidence_rows"]:
        row_target_id, row_planted_idx, source_cell, _source_time, _target_cell, hit, alpha = row
        if int(row_target_id) != target_id or int(row_planted_idx) != planted_idx:
            continue
        source_cell = int(source_cell)
        rr, cc = divmod(source_cell, cols)
        weights[rr, cc] += float(alpha[learned_idx])
        if int(hit):
            oracle[rr, cc] = True

    total = float(weights.sum())
    if total > 0:
        weights = weights / total
    return weights, oracle


def _plot_grid_with_target(
    ax,
    grid: np.ndarray,
    target_cell: int,
    *,
    title: str,
    cmap: str,
    cbar_label: str,
    title_size: float = 8.0,
    label_size: float = 6.5,
) -> None:
    im = ax.imshow(grid, cmap=cmap, aspect="equal")
    rows, cols = grid.shape
    tr, tc = divmod(int(target_cell), cols)
    ax.scatter([tc], [tr], marker="x", s=40, color="#D55E00", linewidths=1.8)
    ax.set_title(title, fontsize=title_size, pad=3)
    ax.set_xticks([])
    ax.set_yticks([])
    cbar = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cbar.ax.tick_params(labelsize=label_size, length=2, pad=1)
    cbar.set_label(cbar_label, fontsize=label_size, labelpad=1)
    cbar.outline.set_linewidth(0.4)


def set_academic_style() -> None:
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "dejavuserif",
        "axes.labelsize": 8,
        "font.size": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "axes.titlesize": 8,
    })


def _plot_grid_subfigure(
    grid: np.ndarray,
    target_cell: int,
    *,
    cmap: str,
    cbar_label: str,
    label_size: float = 7.0,
) -> "tuple[object, object]":
    """Create a single heatmap subfigure without title."""
    import matplotlib.pyplot as plt

    SUBFIG_SIZE = (2.15, 1.75)
    fig, ax = plt.subplots(figsize=SUBFIG_SIZE)
    im = ax.imshow(grid, cmap=cmap, aspect="equal")
    rows, cols = grid.shape
    tr, tc = divmod(int(target_cell), cols)
    ax.scatter([tc], [tr], marker="x", s=40, color="#D55E00", linewidths=1.8)
    ax.set_xticks([])
    ax.set_yticks([])
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cbar.ax.tick_params(labelsize=label_size + 0.5, length=2, pad=1)
    cbar.set_label(cbar_label, fontsize=label_size + 0.5, labelpad=1)
    cbar.outline.set_linewidth(0.4)
    return fig, ax


def _plot_grid_panel(
    fig: object,
    ax: object,
    grid: np.ndarray,
    target_cell: int,
    *,
    cmap: str,
    cbar_label: str,
) -> None:
    """Draw a heatmap panel inside an existing local explanation figure."""
    rows, cols = grid.shape
    tr, tc = divmod(int(target_cell), cols)
    im = ax.imshow(grid, cmap=cmap, aspect="equal")
    ax.scatter([tc], [tr], marker="x", s=34, color="#D55E00", linewidths=1.5)
    ax.set_xticks([])
    ax.set_yticks([])
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cbar.ax.tick_params(labelsize=7, length=2, pad=1)
    cbar.set_label(cbar_label, fontsize=7, labelpad=1)
    cbar.outline.set_linewidth(0.4)


def make_local_explanation_plot(
    args: argparse.Namespace,
    collected: dict[str, np.ndarray],
    alignment: list[tuple[int, int, float]],
) -> None:
    """Generate combined and individual PDFs for the local explanation.

    Each panel is saved as a separate, equally-sized PDF so that they can be
    composed into a single figure via tikz/subfigure in the LaTeX document.
    The combined PDF is kept for manuscripts that include the report directly.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    set_academic_style()

    SUBFIG_SIZE = (2.15, 1.75)

    args.figure_dir.mkdir(parents=True, exist_ok=True)
    rows = int(np.asarray(collected["rows"]).item())
    cols = int(np.asarray(collected["cols"]).item())
    cells = rows * cols
    target_id = _select_explanation_target(collected)
    sample_id = target_id // cells
    target_cell = int(np.asarray(collected["target_cells"])[target_id])
    target_time = int(np.asarray(collected["target_times"])[target_id])

    target = _flat(collected["target"]).astype(np.float64)
    pred = _flat(collected["prediction"]).astype(np.float64)
    pred_std = _flat(collected["pred_aleatoric"]).astype(np.float64)
    pred_epistemic = _flat(collected["pred_epistemic"]).astype(np.float64)
    target_grid = target[sample_id * cells : (sample_id + 1) * cells].reshape(rows, cols)

    learned_for_planted = {planted_idx: learned_idx for learned_idx, planted_idx, _corr in alignment}
    aligned_names = []
    aligned_contribs = []
    aligned_planted = []
    for planted_idx, name in enumerate(PLANTED_CONCEPTS):
        learned_idx = learned_for_planted.get(planted_idx)
        if learned_idx is None:
            continue
        aligned_names.append(_pretty_concept(name))
        aligned_contribs.append(float(collected["learned_contrib"][target_id, learned_idx]))
        aligned_planted.append((planted_idx, learned_idx))

    if not aligned_contribs:
        return

    contribs = np.asarray(aligned_contribs, dtype=np.float64)
    yhat = float(pred[target_id])
    yobs = float(target[target_id])
    std = float(pred_std[target_id])
    lower = max(0.0, yhat - 1.96 * std)
    upper = max(0.0, yhat + 1.96 * std)
    top_order = np.argsort(np.abs(contribs))[::-1]
    first_planted_idx, first_learned_idx = aligned_planted[int(top_order[0])]
    if len(top_order) > 1:
        second_planted_idx, second_learned_idx = aligned_planted[int(top_order[1])]
    else:
        second_planted_idx, second_learned_idx = first_planted_idx, first_learned_idx

    first_grid, first_oracle = _evidence_grid(
        collected,
        target_id=target_id,
        planted_idx=first_planted_idx,
        learned_idx=first_learned_idx,
    )
    second_grid, second_oracle = _evidence_grid(
        collected,
        target_id=target_id,
        planted_idx=second_planted_idx,
        learned_idx=second_learned_idx,
    )

    # --- (a) Target demand heatmap -------------------------------------------
    fig_a, ax_a = _plot_grid_subfigure(
        target_grid,
        target_cell,
        cmap="YlGnBu",
        cbar_label="Demand",
    )
    fig_a.savefig(args.figure_dir / "local_report_target_demand.pdf", bbox_inches="tight")
    plt.close(fig_a)

    # --- (b) Forecast interval -----------------------------------------------
    fig_b, ax_b = plt.subplots(figsize=SUBFIG_SIZE)
    ax_b.errorbar(
        [0],
        [yhat],
        yerr=[[yhat - lower], [upper - yhat]],
        fmt="o",
        color="#0072B2",
        capsize=4,
        label="Pred.",
    )
    ax_b.scatter([0.22], [yobs], marker="D", color="#D55E00", s=28, label="Observed", zorder=3)
    ax_b.set_xlim(-0.35, 0.55)
    ax_b.set_xticks([0, 0.22])
    ax_b.set_xticklabels(["Pred.", "Obs."])
    ax_b.set_ylabel("Demand", labelpad=1)
    ax_b.grid(axis="y", alpha=0.15, linewidth=0.5)
    ax_b.text(
        0.02,
        0.96,
        f"Aleatoric std. = {std:.2f}\nMC epistemic std. = {float(pred_epistemic[target_id]):.2f}",
        transform=ax_b.transAxes,
        va="top",
        ha="left",
        fontsize=7,
        linespacing=1.05,
        bbox=dict(facecolor="white", edgecolor="#D0D0D0", boxstyle="round,pad=0.25", linewidth=0.5),
    )
    fig_b.savefig(args.figure_dir / "local_report_forecast_interval.pdf", bbox_inches="tight")
    plt.close(fig_b)

    # --- (c) Concept contributions bar chart ---------------------------------
    fig_c, ax_c = plt.subplots(figsize=SUBFIG_SIZE)
    y_pos = np.arange(len(aligned_names))
    colors = np.where(contribs >= 0, "#009E73", "#D55E00")
    ax_c.barh(y_pos, contribs, color=colors)
    ax_c.axvline(0.0, color="#666666", linewidth=0.8)
    ax_c.set_yticks(y_pos)
    ax_c.set_yticklabels(aligned_names, fontsize=7.5)
    ax_c.set_xlabel("Mean Contribution", labelpad=2)
    ax_c.grid(axis="x", alpha=0.15, linewidth=0.5)
    fig_c.savefig(args.figure_dir / "local_report_concept_contributions.pdf", bbox_inches="tight")
    plt.close(fig_c)

    # --- (d) Source-attribution map A ---------------------------------------
    fig_d, ax_d = _plot_grid_subfigure(
        first_grid,
        target_cell,
        cmap="Blues",
        cbar_label="Weight",
    )
    rr, cc = np.where(first_oracle)
    if rr.size:
        ax_d.scatter(cc, rr, facecolors="none", edgecolors="#D55E00", s=44, linewidths=1.2)
    fig_d.savefig(args.figure_dir / "local_report_evidence_a.pdf", bbox_inches="tight")
    plt.close(fig_d)

    # --- (e) Source-attribution map B ---------------------------------------
    fig_e, ax_e = _plot_grid_subfigure(
        second_grid,
        target_cell,
        cmap="Blues",
        cbar_label="Weight",
    )
    rr, cc = np.where(second_oracle)
    if rr.size:
        ax_e.scatter(cc, rr, facecolors="none", edgecolors="#D55E00", s=44, linewidths=1.2)
    fig_e.savefig(args.figure_dir / "local_report_evidence_b.pdf", bbox_inches="tight")
    plt.close(fig_e)

    # --- (f) Effect curve ----------------------------------------------------
    fig_f, ax_f = plt.subplots(figsize=SUBFIG_SIZE)
    x = collected["planted_concepts"][:, first_planted_idx]
    truth_y = standardize(collected["planted_effects"][:, first_planted_idx])
    learned_y = standardize(collected["learned_contrib"][:, first_learned_idx])
    bx, by_truth = binned_curve(x, truth_y)
    _bx, by_learned = binned_curve(x, learned_y)
    n = min(len(bx), len(by_learned))
    if n:
        ax_f.plot(bx[:n], by_truth[:n], color="#2E3440", linewidth=1.7, label="Planted")
        ax_f.plot(bx[:n], by_learned[:n], color="#0072B2", linewidth=1.7, linestyle="--", label="Learned")
    current_x = float(collected["planted_concepts"][target_id, first_planted_idx])
    current_y = float(np.interp(current_x, bx[:n], by_learned[:n])) if n else 0.0
    ax_f.scatter([current_x], [current_y], color="#D55E00", s=30, zorder=4)
    ax_f.axhline(0.0, color="#B0B0B0", linewidth=0.7)
    ax_f.set_xlabel("Planted Concept", labelpad=2)
    ax_f.set_ylabel("Standardized Effect", labelpad=1)
    ax_f.legend(frameon=False, loc="best")
    ax_f.grid(alpha=0.15, linewidth=0.5)
    fig_f.savefig(args.figure_dir / "local_report_effect_curve.pdf", bbox_inches="tight")
    plt.close(fig_f)

    # --- Combined report used directly by the paper --------------------------
    fig, axes = plt.subplots(2, 3, figsize=(6.8, 3.55))
    ax = axes[0, 0]
    _plot_grid_panel(fig, ax, target_grid, target_cell, cmap="YlGnBu", cbar_label="Demand")
    ax.set_title("(a) Target Demand")

    ax = axes[0, 1]
    ax.errorbar(
        [0],
        [yhat],
        yerr=[[yhat - lower], [upper - yhat]],
        fmt="o",
        color="#0072B2",
        capsize=4,
        label="Pred.",
    )
    ax.scatter([0.22], [yobs], marker="D", color="#D55E00", s=28, label="Observed", zorder=3)
    ax.set_xlim(-0.35, 0.55)
    ax.set_xticks([0, 0.22])
    ax.set_xticklabels(["Pred.", "Obs."])
    ax.set_ylabel("Demand", labelpad=1)
    ax.grid(axis="y", alpha=0.15, linewidth=0.5)
    ax.text(
        0.03,
        0.96,
        f"Aleatoric std. = {std:.2f}\nMC epistemic std. = {float(pred_epistemic[target_id]):.2f}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=7,
        linespacing=1.05,
        bbox=dict(facecolor="white", edgecolor="#D0D0D0", boxstyle="round,pad=0.25", linewidth=0.5),
    )
    ax.set_title("(b) Forecast Interval")

    ax = axes[0, 2]
    y_pos = np.arange(len(aligned_names))
    colors = np.where(contribs >= 0, "#009E73", "#D55E00")
    ax.barh(y_pos, contribs, color=colors)
    ax.axvline(0.0, color="#666666", linewidth=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(aligned_names, fontsize=7.5)
    ax.set_xlabel("Mean Contribution", labelpad=2)
    ax.grid(axis="x", alpha=0.15, linewidth=0.5)
    ax.set_title("(c) Concept Contributions")

    ax = axes[1, 0]
    _plot_grid_panel(fig, ax, first_grid, target_cell, cmap="Blues", cbar_label="Weight")
    rr, cc = np.where(first_oracle)
    if rr.size:
        ax.scatter(cc, rr, facecolors="none", edgecolors="#D55E00", s=36, linewidths=1.0)
    ax.set_title("(d) Dominant source attribution")

    ax = axes[1, 1]
    _plot_grid_panel(fig, ax, second_grid, target_cell, cmap="Blues", cbar_label="Weight")
    rr, cc = np.where(second_oracle)
    if rr.size:
        ax.scatter(cc, rr, facecolors="none", edgecolors="#D55E00", s=36, linewidths=1.0)
    ax.set_title("(e) Secondary source attribution")

    ax = axes[1, 2]
    if n:
        ax.plot(bx[:n], by_truth[:n], color="#2E3440", linewidth=1.7, label="Planted")
        ax.plot(bx[:n], by_learned[:n], color="#0072B2", linewidth=1.7, linestyle="--", label="Learned")
    ax.scatter([current_x], [current_y], color="#D55E00", s=30, zorder=4)
    ax.axhline(0.0, color="#B0B0B0", linewidth=0.7)
    ax.set_xlabel("Planted Concept", labelpad=2)
    ax.set_ylabel("Standardized Effect", labelpad=1)
    ax.legend(frameon=False, loc="best")
    ax.grid(alpha=0.15, linewidth=0.5)
    ax.set_title("(f) Effect Curve")

    fig.suptitle(f"Local Explanation Report: target cell {target_cell}, time {target_time}", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(args.figure_dir / "synthetic_local_explanation_report.pdf", bbox_inches="tight")
    plt.close(fig)


def make_plots(args: argparse.Namespace, collected: dict[str, np.ndarray], alignment: list[tuple[int, int, float]], metrics: dict[str, float]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    set_academic_style()

    args.figure_dir.mkdir(parents=True, exist_ok=True)
    color_truth = "#2E3440"
    color_model = "#0072B2"
    color_bar = "#009E73"

    fig, axes = plt.subplots(1, len(PLANTED_CONCEPTS), figsize=(13.5, 2.8), sharey=True)
    learned_for_planted = {planted_idx: learned_idx for learned_idx, planted_idx, _corr in alignment}
    for planted_idx, name in enumerate(PLANTED_CONCEPTS):
        ax = axes[planted_idx]
        learned_idx = learned_for_planted.get(planted_idx)
        x = collected["planted_concepts"][:, planted_idx]
        truth_y = collected["planted_effects"][:, planted_idx]
        if learned_idx is None:
            ax.set_title(name.replace("_", "\n"))
            continue
        learned_y = collected["learned_contrib"][:, learned_idx]
        bx, by_truth = binned_curve(x, standardize(truth_y))
        _bx, by_learned = binned_curve(x, standardize(learned_y))
        ax.plot(bx, by_truth, color=color_truth, linewidth=2.0, label="Planted")
        ax.plot(bx[: len(by_learned)], by_learned, color=color_model, linewidth=2.0, linestyle="--", label="Learned")
        ax.axhline(0.0, color="#B0B0B0", linewidth=0.7)
        ax.set_title(name.replace("_", "\n").title())
        ax.set_xlabel("Planted Concept")
        ax.tick_params(axis="both")
    axes[0].set_ylabel("Standardized Effect")
    axes[0].legend(frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(args.figure_dir / "synthetic_effect_recovery.pdf", bbox_inches="tight")
    plt.close(fig)

    rng = np.random.default_rng(0)
    count = collected["true_aleatoric"].shape[0]
    sample = rng.choice(count, size=min(args.max_plot_points, count), replace=False)
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.65), gridspec_kw={"width_ratios": [1.35, 1.0]})
    ax = axes[0]
    ax.scatter(
        collected["true_aleatoric"][sample],
        collected["pred_aleatoric"][sample],
        s=5,
        alpha=0.3,
        color=color_model,
        edgecolors="none",
    )
    ax.set_xlabel("Planted Aleatoric Std.")
    ax.set_ylabel("Predicted Aleatoric Std.")
    ax.set_title(f"Aleatoric Recovery ($r={metrics['aleatoric_corr']:.2f}$)")
    ax.grid(alpha=0.15, linewidth=0.5)

    ax = axes[1]
    epistemic_vals = [
        float(metrics["epistemic_id_mean"]),
        float(metrics["epistemic_ood_mean"]),
    ]
    ax.bar([0, 1], epistemic_vals, color=["#56B4E9", "#D55E00"], width=0.62)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["ID", "Shift"])
    ax.set_ylabel("MC Epistemic Std.")
    ax.set_title(f"Epistemic Shift (x{metrics['epistemic_ood_ratio']:.2f})")
    ax.grid(axis="y", alpha=0.15, linewidth=0.5)
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    fig.tight_layout()
    fig.savefig(args.figure_dir / "synthetic_uncertainty_recovery.pdf", bbox_inches="tight")
    plt.close(fig)

    masses = [metrics[f"evidence_mass_{name}"] for name in PLANTED_CONCEPTS]
    fig, ax = plt.subplots(figsize=(5.8, 2.7))
    ax.bar(np.arange(len(PLANTED_CONCEPTS)), masses, color=color_bar)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Attribution mass")
    ax.set_xticks(np.arange(len(PLANTED_CONCEPTS)))
    ax.set_xticklabels([name.replace("_", "\n").title() for name in PLANTED_CONCEPTS])
    ax.grid(axis="y", alpha=0.15, linewidth=0.5)
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    fig.tight_layout()
    fig.savefig(args.figure_dir / "synthetic_evidence_recovery.pdf", bbox_inches="tight")
    plt.close(fig)
    make_local_explanation_plot(args, collected, alignment)


def main() -> int:
    args = parse_args()
    validate_run_boundary(args)
    torch.set_float32_matmul_precision("high")
    ensure_synthetic_dataset(args)
    artifacts = (
        resolve_synthetic_artifacts(args) if args.model_variant == "bn" else None
    )
    if args.overwrite_results and args.results_csv.exists():
        args.results_csv.unlink()
    all_rows: list[dict[str, float]] = []
    first_collected = None
    first_alignment = None
    first_metrics = None

    for seed in args.seeds:
        model, test_metrics, context = train_one_seed(args, seed)
        if artifacts is not None:
            truth_path = artifacts.truth_path
        else:
            # Preserve the legacy GraphBEAM lookup after training.
            from routenam.data import get_file_name

            truth_path = find_truth_path(
                args, get_file_name(context["test_dl"].dataset.config)
            )
        truth_npz = np.load(truth_path, allow_pickle=True)
        collected = collect_outputs(
            model,
            context["test_dl"],
            context["device"],
            context["graph_kwargs"],
            truth_npz,
            epistemic_method=args.epistemic_method,
            epistemic_samples=args.epistemic_samples,
        )
        ood_epistemic = mean_epistemic_with_event_shift(
            model,
            context["test_dl"],
            context["device"],
            context["graph_kwargs"],
            raw_event_value=args.ood_event_intensity,
            epistemic_method=args.epistemic_method,
            epistemic_samples=args.epistemic_samples,
        )
        recovery, alignment, _corr_matrix = recovery_metrics(
            collected,
            ood_epistemic,
            evidence_active_threshold=args.evidence_active_threshold,
        )
        row: dict[str, object] = {
            "model_variant": args.model_variant,
            "seed": float(seed),
            "num_concepts": float(args.num_concepts),
            "timesteps": float(args.timesteps),
            "best_epoch": float(context["best_epoch"]),
            "elapsed_seconds": float(context["elapsed_seconds"]),
            "epistemic_samples": float(args.epistemic_samples),
            **run_metadata(args),
            **bn_runtime_fields(model),
            **{key: float(value) for key, value in test_metrics.items()},
            **recovery,
        }
        if args.model_variant == "bn":
            row["best_valid_metric"] = float(context["best_valid_metric"])
        row.update(
            save_checkpoint(
                model=model,
                args=args,
                seed=seed,
                row=row,
                artifacts=artifacts,
            )
        )
        all_rows.append(row)
        append_result(args.results_csv, row)
        print(
            f"seed={seed} test_r2={row['r2']:.4f} mae={row['mae']:.4f} "
            f"concept_corr={row['concept_abs_corr_mean']:.4f} "
            f"effect_corr={row['effect_abs_corr_mean']:.4f} "
            f"evidence_mass={row['evidence_mass_mean']:.4f} "
            f"aleatoric_corr={row['aleatoric_corr']:.4f}",
            flush=True,
        )
        if first_collected is None:
            first_collected = collected
            first_alignment = alignment
            first_metrics = row

    write_latex_table(args.table_tex, all_rows)
    if first_collected is not None and first_alignment is not None and first_metrics is not None:
        make_plots(args, first_collected, first_alignment, first_metrics)
    print(f"results_csv={args.results_csv}")
    print(f"table_tex={args.table_tex}")
    print(f"figure_dir={args.figure_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
