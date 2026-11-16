from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from routenam.paths import DEFAULT_DATA_DIR, format_path_token


CONCEPT_NAMES = (
    "target_memory",
    "neighbor_spillover",
    "event_zone_pulse",
    "commute_corridor",
    "supply_pressure",
)

ADDITIONAL_FEATURE_NAMES = (
    "hour_sin",
    "hour_cos",
    "is_weekend",
    "event_intensity",
    "weather_pressure",
    "linear_trend",
)

EVIDENCE_DESCRIPTIONS = (
    "same cell at previous observed time",
    "four-neighbor demand at previous observed time",
    "persistent exogenous event intensity and event-zone cells",
    "periodic time signal with fixed corridor cells",
    "same-cell previous supply relative to previous demand",
)


@dataclass(frozen=True)
class SyntheticSTExplainabilityConfig:
    city: str = "SyntheticSTExplainEasy"
    steps: int = 2048
    rows: int = 8
    cols: int = 8
    additional_features: int = len(ADDITIONAL_FEATURE_NAMES)
    grid_cell_size: int = 1000
    time_bin_size: float = 1.0
    seed: int = 13
    difficulty: str = "easy"
    event_probability: float | None = None
    min_event_duration: int | None = None
    max_event_duration: int | None = None
    max_mean: float | None = None


@dataclass(frozen=True)
class SyntheticSTExplainabilityPaths:
    data_path: Path
    truth_path: Path


def synthetic_dataset_name(config: SyntheticSTExplainabilityConfig) -> str:
    return (
        f"{config.city}_gcs_{format_path_token(config.grid_cell_size)}_"
        f"tbs_{format_path_token(config.time_bin_size)}_d1_{config.steps}_"
        f"d2_{config.rows}_d3_{config.cols}_addf_{config.additional_features}.npy"
    )


def _normalized_grid(rows: int, cols: int) -> tuple[np.ndarray, np.ndarray]:
    row = np.linspace(0.0, 1.0, rows, dtype=np.float32)[:, None]
    col = np.linspace(0.0, 1.0, cols, dtype=np.float32)[None, :]
    return np.broadcast_to(row, (rows, cols)), np.broadcast_to(col, (rows, cols))


def _scale01(values: np.ndarray) -> np.ndarray:
    lo = float(values.min())
    hi = float(values.max())
    if hi - lo <= 1e-12:
        return np.zeros_like(values, dtype=np.float32)
    return ((values - lo) / (hi - lo)).astype(np.float32)


def _four_neighbor_mean(values: np.ndarray) -> np.ndarray:
    total = np.zeros_like(values, dtype=np.float32)
    count = np.zeros_like(values, dtype=np.float32)

    total[1:, :] += values[:-1, :]
    count[1:, :] += 1.0
    total[:-1, :] += values[1:, :]
    count[:-1, :] += 1.0
    total[:, 1:] += values[:, :-1]
    count[:, 1:] += 1.0
    total[:, :-1] += values[:, 1:]
    count[:, :-1] += 1.0
    return total / np.maximum(count, 1.0)


def _make_spatial_maps(rows: int, cols: int) -> dict[str, np.ndarray]:
    row, col = _normalized_grid(rows, cols)
    center = np.exp(-(((row - 0.42) ** 2) + ((col - 0.46) ** 2)) / (2.0 * 0.18**2))
    center = _scale01(center)

    event_zone = ((row >= 0.55) & (col >= 0.55)).astype(np.float32)
    corridor = np.exp(-np.abs(row - 0.48) / 0.12) + 0.65 * np.exp(-np.abs(col - 0.30) / 0.10)
    corridor = _scale01(corridor)
    base = 0.35 + 0.75 * center + 0.45 * corridor + 0.20 * event_zone
    base = _scale01(base)
    return {
        "center_map": center.astype(np.float32),
        "event_zone": event_zone.astype(np.float32),
        "corridor_map": corridor.astype(np.float32),
        "base_map": base.astype(np.float32),
    }


def _difficulty_settings(config: SyntheticSTExplainabilityConfig) -> dict[str, Any]:
    if config.difficulty == "standard":
        settings: dict[str, Any] = {
            "event_probability": 0.055,
            "min_event_duration": 8,
            "max_event_duration": 20,
            "max_mean": 90.0,
            "event_amplitude": (0.45, 1.0),
            "weather_noise": 0.08,
            "base_offset": 0.45,
            "base_scale": 2.00,
            "memory_coef": 0.72,
            "neighbor_coef": 0.58,
            "event_coef": 1.35,
            "commute_coef": 0.66,
            "supply_coef": -0.42,
            "weekend_coef": -0.10,
            "weather_coef": 0.10,
            "rebound_coef": 0.05,
            "disp_base": 0.14,
            "disp_event": 0.55,
            "disp_neighbor": 0.07,
            "disp_weather": 0.08,
            "disp_clip": (0.05, 1.40),
            "supply_prev": 0.45,
            "supply_neighbor": 0.25,
            "supply_base": 0.85,
            "supply_event": 0.50,
            "supply_offset": 0.75,
            "supply_rebound": 0.05,
        }
    elif config.difficulty == "easy":
        settings = {
            "event_probability": 0.16,
            "min_event_duration": 16,
            "max_event_duration": 36,
            "max_mean": 75.0,
            "event_amplitude": (0.80, 1.0),
            "weather_noise": 0.025,
            "base_offset": 0.75,
            "base_scale": 1.10,
            "memory_coef": 0.95,
            "neighbor_coef": 0.80,
            "event_coef": 1.70,
            "commute_coef": 0.95,
            "supply_coef": -1.30,
            "weekend_coef": -0.04,
            "weather_coef": 0.04,
            "rebound_coef": 0.0,
            "disp_base": 0.035,
            "disp_event": 0.075,
            "disp_neighbor": 0.025,
            "disp_weather": 0.020,
            "disp_clip": (0.02, 0.35),
            "supply_prev": 0.06,
            "supply_neighbor": 0.05,
            "supply_base": 2.20,
            "supply_event": 0.45,
            "supply_offset": 1.90,
            "supply_rebound": 0.0,
            "supply_cycle_weight": 0.95,
        }
    else:
        raise ValueError("Synthetic difficulty must be either 'easy' or 'standard'.")

    if config.event_probability is not None:
        settings["event_probability"] = float(config.event_probability)
    if config.min_event_duration is not None:
        settings["min_event_duration"] = int(config.min_event_duration)
    if config.max_event_duration is not None:
        settings["max_event_duration"] = int(config.max_event_duration)
    if config.max_mean is not None:
        settings["max_mean"] = float(config.max_mean)
    return settings


def _make_event_intensity(
    config: SyntheticSTExplainabilityConfig,
    rng: np.random.Generator,
    settings: dict[str, Any],
) -> np.ndarray:
    event = np.zeros(config.steps, dtype=np.float32)
    t = 0
    while t < config.steps:
        if rng.random() < settings["event_probability"]:
            duration = int(rng.integers(settings["min_event_duration"], settings["max_event_duration"] + 1))
            amplitude = float(rng.uniform(*settings["event_amplitude"]))
            ramp = np.hanning(max(duration, 3)).astype(np.float32)
            if ramp.max() > 0:
                ramp = ramp / ramp.max()
            stop = min(config.steps, t + duration)
            event[t:stop] = np.maximum(event[t:stop], amplitude * ramp[: stop - t])
            t += duration
        else:
            t += int(rng.integers(2, 8))
    if float(event.max()) <= 0.0:
        duration = min(max(settings["min_event_duration"], 3), config.steps)
        start = max((config.steps - duration) // 2, 0)
        ramp = np.hanning(max(duration, 3)).astype(np.float32)
        if ramp.max() > 0:
            ramp = ramp / ramp.max()
        event[start : start + duration] = 0.75 * ramp[:duration]
    return event


def _make_additional_features(
    config: SyntheticSTExplainabilityConfig,
    rng: np.random.Generator,
    settings: dict[str, Any],
) -> np.ndarray:
    t = np.arange(config.steps, dtype=np.float32)
    hour = np.mod(t, 24.0)
    weekday = np.mod(np.floor(t / 24.0), 7.0)
    event = _make_event_intensity(config, rng, settings)
    weather = 0.50 + 0.25 * np.sin(2.0 * np.pi * t / (24.0 * 9.0) + 0.8)
    weather = weather + settings["weather_noise"] * rng.normal(size=config.steps)
    weather = np.clip(weather, 0.0, 1.0)
    trend = _scale01(t)

    features = np.stack(
        (
            np.sin(2.0 * np.pi * hour / 24.0),
            np.cos(2.0 * np.pi * hour / 24.0),
            (weekday >= 5.0).astype(np.float32),
            event,
            weather.astype(np.float32),
            trend,
        ),
        axis=1,
    ).astype(np.float32)

    if config.additional_features != features.shape[1]:
        raise ValueError(
            f"Synthetic benchmark expects {features.shape[1]} additional features, "
            f"got {config.additional_features}."
        )
    return features


def _positive_cycle(hour: float, peak: float, width: float = 5.0) -> float:
    distance = min(abs(hour - peak), 24.0 - abs(hour - peak))
    return float(np.exp(-(distance**2) / (2.0 * width**2)))


def generate_synthetic_st_explainability(
    config: SyntheticSTExplainabilityConfig,
    *,
    innovation_correlation: float | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Generate a loader-compatible ST explainability benchmark.

    The returned matrix follows the repository data convention:
    flattened demand block, flattened supply block, and exogenous features.
    A separate truth dictionary stores planted concept values, concept effects,
    mean rates, dispersion, and spatial maps for explainability evaluation.
    """

    if config.steps < 32:
        raise ValueError("Synthetic benchmark needs at least 32 steps.")
    if config.rows < 2 or config.cols < 2:
        raise ValueError("Synthetic benchmark needs a grid with at least 2x2 cells.")
    if innovation_correlation is not None and not 0 <= innovation_correlation <= 1:
        raise ValueError("Innovation correlation must lie in [0,1]")

    rng = np.random.default_rng(config.seed)
    copula_rng = (
        np.random.default_rng(config.seed + 1701)
        if innovation_correlation is not None else None
    )
    settings = _difficulty_settings(config)
    maps = _make_spatial_maps(config.rows, config.cols)
    additional = _make_additional_features(config, rng, settings)
    demand = np.zeros((config.steps, config.rows, config.cols), dtype=np.float32)
    supply = np.zeros_like(demand)
    raw_concepts = np.zeros((*demand.shape, len(CONCEPT_NAMES)), dtype=np.float32)
    effects = np.zeros_like(raw_concepts)
    mu = np.zeros_like(demand)
    dispersion = np.zeros_like(demand)
    clipping = np.zeros((config.steps, 3), dtype=np.float32)

    max_mean = float(settings["max_mean"])
    base_rate = settings["base_offset"] + settings["base_scale"] * maps["base_map"]
    demand[0] = rng.poisson(base_rate).astype(np.float32)
    supply[0] = rng.poisson(base_rate + 1.0).astype(np.float32)
    mu[0] = base_rate
    dispersion[0] = 0.25

    for t in range(1, config.steps):
        prev = demand[t - 1]
        prev2 = demand[t - 2] if t > 1 else prev
        prev_supply = supply[t - 1]
        neighbor = _four_neighbor_mean(prev)

        hour = float(t % 24)
        morning = _positive_cycle(hour, peak=8.0)
        evening = _positive_cycle(hour, peak=17.0)
        weekend = additional[t, 2]
        event = additional[t, 3]
        weather = additional[t, 4]

        target_memory = np.log1p(prev) * (0.35 + 0.65 * maps["center_map"])
        neighbor_spillover = np.log1p(neighbor)
        event_zone_pulse = event * maps["event_zone"]
        commute_corridor = (morning + 0.85 * evening) * maps["corridor_map"] * (1.0 - 0.25 * weekend)
        supply_pressure = np.maximum(np.log1p(prev_supply) - np.log1p(prev + 1.0), 0.0)
        positive_rebound = np.maximum(prev - prev2, 0.0)

        raw_concepts[t, ..., 0] = target_memory
        raw_concepts[t, ..., 1] = neighbor_spillover
        raw_concepts[t, ..., 2] = event_zone_pulse
        raw_concepts[t, ..., 3] = commute_corridor
        raw_concepts[t, ..., 4] = supply_pressure

        effects[t, ..., 0] = settings["memory_coef"] * np.tanh(0.52 * target_memory)
        effects[t, ..., 1] = settings["neighbor_coef"] * np.tanh(0.48 * neighbor_spillover)
        effects[t, ..., 2] = settings["event_coef"] * event_zone_pulse
        effects[t, ..., 3] = settings["commute_coef"] * commute_corridor
        effects[t, ..., 4] = settings["supply_coef"] * np.tanh(0.58 * supply_pressure)

        log_rate = (
            np.log(base_rate + 1e-4)
            + settings["weekend_coef"] * weekend
            + settings["weather_coef"] * weather
            + effects[t].sum(axis=-1)
            + settings["rebound_coef"] * np.tanh(positive_rebound)
        )
        mean = np.exp(np.clip(log_rate, -4.0, np.log(max_mean)))
        disp = (
            settings["disp_base"]
            + settings["disp_event"] * event_zone_pulse
            + settings["disp_neighbor"] * np.tanh(neighbor_spillover)
            + settings["disp_weather"] * weather
        )
        disp = np.clip(disp, *settings["disp_clip"]).astype(np.float32)

        gamma_shape = 1.0 / disp
        gamma_scale = np.maximum(mean * disp, 1e-5)
        if copula_rng is None:
            rate = rng.gamma(shape=gamma_shape, scale=gamma_scale)
            demand[t] = rng.poisson(np.clip(rate, 0.0, max_mean * 2.0)).astype(np.float32)
        else:
            from scipy.stats import gamma, poisson

            rate = gamma.ppf(
                _copula_uniforms(copula_rng, gamma_shape.shape, innovation_correlation),
                a=gamma_shape, scale=gamma_scale,
            )
            demand[t] = poisson.ppf(
                _copula_uniforms(copula_rng, gamma_shape.shape, innovation_correlation),
                mu=np.clip(rate, 0.0, max_mean * 2.0),
            ).astype(np.float32)
            clipping[t, 0] = np.mean((log_rate < -4.0) | (log_rate > np.log(max_mean)))
            clipping[t, 1] = np.mean(rate > max_mean * 2.0)

        supply_mean = (
            settings["supply_prev"] * prev
            + settings["supply_neighbor"] * neighbor
            + settings["supply_base"] * maps["base_map"]
            + settings["supply_offset"]
        )
        supply_mean = supply_mean + settings["supply_event"] * event_zone_pulse
        supply_mean = supply_mean + settings["supply_rebound"] * positive_rebound
        if settings.get("supply_cycle_weight", 0.0) > 0.0:
            night_rebalance = _positive_cycle(hour, peak=3.0, width=5.5)
            supply_mean = supply_mean * (0.75 + settings["supply_cycle_weight"] * night_rebalance + 0.15 * weather)
        if copula_rng is None:
            supply[t] = rng.poisson(np.clip(supply_mean, 0.05, max_mean * 2.0)).astype(np.float32)
        else:
            supply[t] = poisson.ppf(
                _copula_uniforms(copula_rng, supply_mean.shape, innovation_correlation),
                mu=np.clip(supply_mean, 0.05, max_mean * 2.0),
            ).astype(np.float32)
            clipping[t, 2] = np.mean((supply_mean < 0.05) | (supply_mean > max_mean * 2.0))
        mu[t] = mean.astype(np.float32)
        dispersion[t] = disp

    concept_min = raw_concepts.reshape(-1, len(CONCEPT_NAMES)).min(axis=0)
    concept_max = raw_concepts.reshape(-1, len(CONCEPT_NAMES)).max(axis=0)
    concepts = (raw_concepts - concept_min.reshape(1, 1, 1, -1)) / (
        concept_max.reshape(1, 1, 1, -1) - concept_min.reshape(1, 1, 1, -1) + 1e-6
    )

    demand_flat = demand.reshape(config.steps, config.rows * config.cols)
    supply_flat = supply.reshape(config.steps, config.rows * config.cols)
    matrix = np.concatenate((demand_flat, supply_flat, additional), axis=1).astype(np.float32)

    aleatoric_std = np.sqrt(mu + dispersion * mu * mu).astype(np.float32)
    truth: dict[str, np.ndarray] = {
        "concepts": concepts.astype(np.float32),
        "raw_concepts": raw_concepts,
        "effects": effects,
        "mu": mu.astype(np.float32),
        "dispersion": dispersion,
        "aleatoric_std": aleatoric_std,
        "demand": demand,
        "supply": supply,
        "additional_features": additional,
        "concept_min": concept_min.astype(np.float32),
        "concept_max": concept_max.astype(np.float32),
        "concept_names": np.asarray(CONCEPT_NAMES),
        "additional_feature_names": np.asarray(ADDITIONAL_FEATURE_NAMES),
        "evidence_descriptions": np.asarray(EVIDENCE_DESCRIPTIONS),
        "metadata_json": np.asarray(json.dumps(asdict(config), sort_keys=True)),
    }
    truth.update(maps)
    if innovation_correlation is not None:
        truth["innovation_correlation"] = np.asarray(innovation_correlation)
        truth["innovation_sampler"] = np.asarray("gaussian_copula_gamma_poisson_with_original_rate_clipping")
        truth["innovation_clipping_fraction"] = clipping
    return matrix, truth


def _copula_uniforms(rng, shape, correlation):
    """Correlate cell innovations while preserving uniform marginal draws."""
    from scipy.special import ndtr

    common = rng.standard_normal()
    independent = rng.standard_normal(shape)
    z = np.sqrt(correlation) * common + np.sqrt(1 - correlation) * independent
    return np.clip(ndtr(z), 1e-10, 1 - 1e-10)


def write_synthetic_st_explainability(
    output_dir: Path,
    config: SyntheticSTExplainabilityConfig,
    *,
    overwrite: bool = False,
) -> SyntheticSTExplainabilityPaths:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data_path = output_dir / synthetic_dataset_name(config)
    truth_path = data_path.with_name(f"{data_path.stem}_truth.npz")

    if not overwrite and (data_path.exists() or truth_path.exists()):
        raise FileExistsError(f"Synthetic dataset already exists: {data_path} / {truth_path}")

    matrix, truth = generate_synthetic_st_explainability(config)
    np.save(data_path, matrix)
    np.savez_compressed(truth_path, **truth)
    return SyntheticSTExplainabilityPaths(data_path=data_path, truth_path=truth_path)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate the synthetic ST-GraphBEAM explainability benchmark.")
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_DATA_DIR / "synthetic_explainability")
    parser.add_argument("--city", default="SyntheticSTExplainEasy")
    parser.add_argument("--steps", type=int, default=2048)
    parser.add_argument("--rows", type=int, default=8)
    parser.add_argument("--cols", type=int, default=8)
    parser.add_argument("--grid_cell_size", type=int, default=1000)
    parser.add_argument("--time_bin_size", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--difficulty", choices=["easy", "standard"], default="easy")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    config = SyntheticSTExplainabilityConfig(
        city=args.city,
        steps=args.steps,
        rows=args.rows,
        cols=args.cols,
        grid_cell_size=args.grid_cell_size,
        time_bin_size=args.time_bin_size,
        seed=args.seed,
        difficulty=args.difficulty,
    )
    paths = write_synthetic_st_explainability(args.output_dir, config, overwrite=args.overwrite)
    matrix = np.load(paths.data_path)
    truth = np.load(paths.truth_path)
    demand_cells = config.rows * config.cols
    demand = matrix[:, :demand_cells]
    print(f"data_path={paths.data_path}")
    print(f"truth_path={paths.truth_path}")
    print(f"matrix_shape={matrix.shape}")
    print(f"demand_mean={demand.mean():.4f} demand_std={demand.std():.4f} demand_zero_frac={(demand == 0).mean():.4f}")
    print(f"difficulty={config.difficulty}")
    print(f"concept_shape={truth['concepts'].shape} effect_shape={truth['effects'].shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
