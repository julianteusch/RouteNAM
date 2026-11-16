from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .paths import DEFAULT_DATA_DIR, DEFAULT_RESULTS_DIR


@dataclass
class TrainingConfig:
    random_seed: int = 42
    name: str = "None"
    learning_rate: float = 1e-3
    weight_decay: float = 1e-3
    epochs: int = 500
    hpt_patience: int = 100
    batch_size: int = 128
    timesteps: int = 4
    predict_ahead: int = 0
    grid_cell_size: int = 1000
    time_bin_size: float = 1
    hyperparam_runs: int = 3
    test_size: float = 0.1
    train_size: float = 0.8
    city: str = "Austin"
    neighborhood_size: int = 1
    model: str = "ST-GraphBEAM"
    single_cell: bool = False
    no_normalize: bool = False
    device: str | torch.device = "cuda"
    data_dir: Path = DEFAULT_DATA_DIR
    results_dir: Path = DEFAULT_RESULTS_DIR
    log_folder: Path = DEFAULT_RESULTS_DIR / "logs"
    use_supply: bool = False
    reduce_data: int = 0
    d1: int = 0
    d2: int = 0
    d3: int = 0
    additional_features: int = 0
    static_spatial_features: Any | None = None
    static_spatial_feature_names: tuple[str, ...] = ()
    static_spatial_feature_count: int = 0

    @property
    def nof_input_timesteps(self) -> int:
        return self.timesteps


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("-rs", "--random_seed", type=int, default=42, help="The random seed for the experiment.")
    parser.add_argument("-n", "--name", type=str, help="The name of the run.", default="None")
    parser.add_argument("-lr", "--learning_rate", type=float, default=1e-3)
    parser.add_argument("-wd", "--weight_decay", type=float, default=1e-3)
    parser.add_argument("-e", "--epochs", type=int, default=500)
    parser.add_argument("-hptp", "--hpt_patience", type=int, default=100)
    parser.add_argument("-bs", "--batch_size", type=int, default=128)
    parser.add_argument("-noits", "--timesteps", type=int, default=4)
    parser.add_argument("--predict_ahead", type=int, default=0)
    parser.add_argument("-gcs", "--grid_cell_size", type=int, default=1000)
    parser.add_argument("-tbs", "--time_bin_size", type=float, default=1)
    parser.add_argument("--hyperparam_runs", type=int, default=3)
    parser.add_argument("--test_size", type=float, default=0.1)
    parser.add_argument("--train_size", type=float, default=0.8)
    parser.add_argument("--city", type=str, default="Austin")
    parser.add_argument("--neighborhood_size", type=int, default=1)
    parser.add_argument("--model", choices=("ST-GraphBEAM", "ST-GraphBEAM-BN"), default="ST-GraphBEAM")
    parser.add_argument("--no_normalize", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--data_dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--results_dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--log_folder", type=Path, default=DEFAULT_RESULTS_DIR / "logs")
    parser.add_argument("--use_supply", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--reduce_data", type=int, default=0)
    return parser


def parse_training_config(param=None) -> TrainingConfig:
    namespace = build_arg_parser().parse_args(param)
    return TrainingConfig(**vars(namespace))
