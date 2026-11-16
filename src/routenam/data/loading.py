import re

import numpy as np
from torch.utils.data import DataLoader

from ..graph_paths import find_data_file

from .datasets import DemandDataset
from .row_index import load_row_indices


DATA_FILENAME_RE = re.compile(
    r".*_gcs_(?P<grid_cell_size>[^_]+)_tbs_(?P<time_bin_size>[^_]+)"
    r"_d1_(?P<d1>\d+)_d2_(?P<d2>\d+)_d3_(?P<d3>\d+)_addf_(?P<additional_features>\d+)\.npy$"
)


def parse_shape_from_filename(filename):
    match = DATA_FILENAME_RE.match(str(filename))
    if match is None:
        raise ValueError(f"Could not parse data shape from filename: {filename}")
    return {
        "d1": int(match.group("d1")),
        "d2": int(match.group("d2")),
        "d3": int(match.group("d3")),
        "additional_features": int(match.group("additional_features")),
    }


def create_dataloaders(m, config, return_means_stds=False):
    nof_timesteps = m.shape[0]
    test_size = int(nof_timesteps * config.test_size)
    train_end = int((nof_timesteps - nof_timesteps * config.test_size) * config.train_size)

    train_ds = DemandDataset(m[:train_end], config)
    test_ds = DemandDataset(m[-test_size:], config, means=train_ds.means, stds=train_ds.stds)
    valid_ds = DemandDataset(m[train_end:-test_size], config, means=train_ds.means, stds=train_ds.stds)

    train_dl = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True)
    test_dl = DataLoader(test_ds, batch_size=config.batch_size, shuffle=False)
    valid_dl = DataLoader(valid_ds, batch_size=config.batch_size, shuffle=False)

    if return_means_stds:
        return (
            test_dl,
            train_dl,
            valid_dl,
            [test_ds.means, train_ds.means, valid_ds.means],
            [test_ds.stds, train_ds.stds, valid_ds.stds],
        )
    return test_dl, train_dl, valid_dl


def load_data(config):
    path = find_data_file(config)
    print(path.name)
    shape = parse_shape_from_filename(path.name)
    config.d1 = shape["d1"]
    config.d2 = shape["d2"]
    config.d3 = shape["d3"]
    config.additional_features = shape["additional_features"]
    config.static_spatial_features = None
    config.static_spatial_feature_names = ()
    config.static_spatial_feature_count = 0

    matrix = np.load(path)
    matrix_index = load_row_indices(path, expected_len=matrix.shape[0])
    if matrix_index is None:
        matrix_index = np.arange(matrix.shape[0], dtype=np.int64)
    matrix = np.concatenate((matrix_index.reshape(matrix_index.shape[0], 1), matrix), axis=1)

    if config.reduce_data > 0:
        demand_filter = np.asarray(
            [int(matrix[i, 1:config.d2 * config.d3].sum()) >= config.reduce_data for i in range(matrix.shape[0])]
        )
        matrix = matrix[:][demand_filter]
        config.d1 = matrix.shape[0]

    return config, matrix


def get_file_name(config):
    return find_data_file(config).name
