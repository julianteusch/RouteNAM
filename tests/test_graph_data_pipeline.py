from pathlib import Path

import numpy as np

from routenam.config import TrainingConfig, parse_training_config
from routenam.data import create_dataloaders, get_file_name, load_data, parse_shape_from_filename
from routenam.graph_paths import find_temporal_od_graph_artifact, temporal_od_graph_candidates


def test_branch_config_defaults_to_st_graphbeam():
    config = parse_training_config(["--device", "cpu", "--timesteps", "3"])
    assert config.model == "ST-GraphBEAM"
    assert config.timesteps == 3
    assert config.nof_input_timesteps == 3
    assert config.single_cell is False


def test_grid_dataset_lookup_and_loader_contract(tmp_path: Path):
    filename = "ToyCity_gcs_2500_tbs_3_d1_24_d2_2_d3_3_addf_2.npy"
    data_path = tmp_path / filename
    rng = np.random.default_rng(7)
    matrix = rng.uniform(size=(24, 2 * 2 * 3 + 2)).astype(np.float32)
    np.save(data_path, matrix)
    config = TrainingConfig(
        city="ToyCity",
        grid_cell_size=2500,
        time_bin_size=3.0,
        timesteps=3,
        batch_size=4,
        data_dir=tmp_path,
        device="cpu",
    )

    config, loaded = load_data(config)
    _test, train, _valid = create_dataloaders(loaded, config)
    inputs, target = next(iter(train))

    assert get_file_name(config) == filename
    assert parse_shape_from_filename(filename)["additional_features"] == 2
    assert len(inputs) == 3
    assert inputs[0].shape[1:] == (3, 2, 3)
    assert target.shape[1:] == (1, 2, 3)


def test_od_artifact_lookup_prefers_context_enriched_graph(tmp_path: Path):
    candidates = temporal_od_graph_candidates(tmp_path, "ToyCity", 2500, 3.0)
    candidates[-1].touch()
    candidates[0].touch()

    selected = find_temporal_od_graph_artifact(tmp_path, "ToyCity", 2500, 3.0, require_exists=True)

    assert selected == candidates[0]
