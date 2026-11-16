import numpy as np


def test_synthetic_explainability_generator_is_loader_compatible(tmp_path):
    from routenam.config import TrainingConfig
    from routenam.data import create_dataloaders, load_data
    from routenam.synthetic import SyntheticSTExplainabilityConfig, write_synthetic_st_explainability

    synthetic_config = SyntheticSTExplainabilityConfig(
        steps=192,
        rows=4,
        cols=3,
        seed=7,
        city="SyntheticTiny",
    )
    paths = write_synthetic_st_explainability(tmp_path, synthetic_config)

    raw = np.load(paths.data_path)
    cells = synthetic_config.rows * synthetic_config.cols
    assert raw.shape == (synthetic_config.steps, 2 * cells + synthetic_config.additional_features)
    assert np.isfinite(raw).all()
    assert (raw[:, : 2 * cells] >= 0).all()

    truth = np.load(paths.truth_path)
    assert truth["concepts"].shape == (synthetic_config.steps, synthetic_config.rows, synthetic_config.cols, 5)
    assert truth["effects"].shape == truth["concepts"].shape
    assert truth["aleatoric_std"].shape == (synthetic_config.steps, synthetic_config.rows, synthetic_config.cols)

    training_config = TrainingConfig(
        city=synthetic_config.city,
        grid_cell_size=synthetic_config.grid_cell_size,
        time_bin_size=synthetic_config.time_bin_size,
        timesteps=4,
        batch_size=8,
        data_dir=tmp_path,
        device="cpu",
    )
    training_config, matrix = load_data(training_config)
    assert matrix.shape == (synthetic_config.steps, 1 + raw.shape[1])

    _test_dl, train_dl, _valid_dl = create_dataloaders(matrix, training_config)
    (x_demand, x_supply, x_add), y = next(iter(train_dl))
    assert x_demand.shape[1:] == (training_config.timesteps, synthetic_config.rows, synthetic_config.cols)
    assert x_supply.shape[1:] == x_demand.shape[1:]
    assert x_add.shape[1:] == (synthetic_config.additional_features,)
    assert y.shape[1:] == (1, synthetic_config.rows, synthetic_config.cols)
