import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from .normalization import NormalizationStats


class DemandDataset(Dataset):
    def __init__(self, matrix, config, means=None, stds=None):
        self.m = torch.tensor(matrix, dtype=torch.float32)
        self.config = config
        static_spatial_features = getattr(config, "static_spatial_features", None)
        self.static_spatial_features = None
        if static_spatial_features is not None:
            self.static_spatial_features = torch.as_tensor(static_spatial_features, dtype=torch.float32)
            if self.static_spatial_features.dim() not in {3, 4}:
                raise ValueError(
                    "Expected spatial features [F,R,C] or temporal features [T,F,R,C], "
                    f"got {tuple(self.static_spatial_features.shape)}"
                )
            if self.static_spatial_features.shape[-2:] != (self.config.d2, self.config.d3):
                raise ValueError(
                    "Static spatial feature grid does not match dataset grid: "
                    f"{tuple(self.static_spatial_features.shape[-2:])} vs {(self.config.d2, self.config.d3)}"
                )
        self.usable_indices = self.get_usable_indices()
        if means is None or stds is None:
            stats = self._get_normalization_stats()
            self.means, self.stds = stats.as_tuple()
        else:
            self.means, self.stds = means, stds

        self.normalize_demand = transforms.Normalize(self.means[0], self.stds[0])
        self.normalize_supply = transforms.Normalize(self.means[1], self.stds[1])
        self.normalize_additional_features = transforms.Normalize(
            self.means[2:], self.stds[2:]
        )

    def __len__(self):
        return len(self.usable_indices)

    def __getitem__(self, i):
        matrix_index = self.usable_indices[i]

        x_demand = self.m[
            matrix_index: matrix_index + self.config.nof_input_timesteps,
            1: -(self.config.additional_features + self.config.d2 * self.config.d3),
        ]
        x_supply = self.m[
            matrix_index: matrix_index + self.config.nof_input_timesteps,
            1 + self.config.d2 * self.config.d3: -self.config.additional_features,
        ]
        x_add = self.m[matrix_index, -self.config.additional_features:]

        if not self.config.single_cell and not self.config.no_normalize:
            x_demand = self.normalize_demand(
                x_demand.reshape((self.config.nof_input_timesteps, self.config.d2 * self.config.d3, 1, 1))
            ).clone().detach().requires_grad_(True).reshape(
                self.config.nof_input_timesteps, self.config.d2, self.config.d3
            )
            x_supply = self.normalize_supply(
                x_supply.reshape((self.config.nof_input_timesteps, self.config.d2 * self.config.d3, 1, 1))
            ).clone().detach().requires_grad_(True).reshape(
                self.config.nof_input_timesteps, self.config.d2, self.config.d3
            )
            x_add = self.normalize_additional_features(
                x_add.reshape((1, self.config.additional_features, 1, 1))
            ).squeeze()

        y_index = matrix_index + self.config.nof_input_timesteps + self.config.predict_ahead + 1
        y_demand = self.m[
            y_index: y_index + 1,
            1: -(self.config.additional_features + self.config.d2 * self.config.d3),
        ].reshape((1, self.config.d2, self.config.d3))

        if self.static_spatial_features is not None:
            return (x_demand, x_supply, x_add, self._spatial_features_for_sample(matrix_index)), y_demand
        return (x_demand, x_supply, x_add), y_demand

    def _spatial_features_for_sample(self, matrix_index: int):
        if self.static_spatial_features.dim() == 3:
            return self.static_spatial_features
        global_index = int(self.m[matrix_index, 0].item())
        feature_end = global_index + self.config.nof_input_timesteps
        if feature_end > self.static_spatial_features.shape[0]:
            raise IndexError(
                "Temporal spatial features are shorter than the requested input window: "
                f"{feature_end} > {self.static_spatial_features.shape[0]}"
            )
        return self.static_spatial_features[global_index:feature_end]

    def _get_normalization_stats(self):
        demand_slice = self.m[self.usable_indices, 1: self.config.d2 * self.config.d3 + 1]
        supply_slice = self.m[
            self.usable_indices,
            1 + self.config.d2 * self.config.d3: -self.config.additional_features,
        ]
        additional_slice = self.m[self.usable_indices, -self.config.additional_features:]
        means = torch.tensor(
            np.concatenate(
                (
                    demand_slice.mean().reshape(1),
                    supply_slice.mean().reshape(1),
                    additional_slice.mean(axis=0),
                ),
                axis=0,
            )
        )
        stds = torch.tensor(
            np.concatenate(
                (
                    demand_slice.std().reshape(1),
                    supply_slice.std().reshape(1),
                    additional_slice.std(axis=0),
                ),
                axis=0,
            )
        )
        return NormalizationStats(means=means, stds=stds)

    def _get_mean_and_std(self):
        return self._get_normalization_stats().as_tuple()

    def inverse_normalize_demand(self, x_demand):
        return (x_demand * self.stds[0]) + self.means[0]

    def inverse_normalize_additional_features(self, x_add):
        expanded_stds = self.stds[1:].reshape(1, -1)
        expanded_means = self.means[1:].reshape(1, -1)
        return (x_add * expanded_stds) + expanded_means

    def get_usable_indices(self):
        usable_indices = []
        matrix_indices = self.m[:, :1].numpy().flatten()
        y_offset = self.config.nof_input_timesteps + self.config.predict_ahead + 1
        required_len = y_offset + 1
        for i in range(self.m.shape[0]):
            if i + y_offset >= self.m.shape[0]:
                continue
            expected_indices = matrix_indices[i] + np.arange(required_len)
            actual_indices = matrix_indices[i: i + required_len]
            if np.array_equal(actual_indices, expected_indices):
                usable_indices.append(i)
        return usable_indices
