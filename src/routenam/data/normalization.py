from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class NormalizationStats:
    means: torch.Tensor
    stds: torch.Tensor

    def as_tuple(self):
        return self.means, self.stds
