import warnings

import torch


def mean_relative_error(
        predicted_values: torch.Tensor,
        target_values: torch.Tensor,
        mask: torch.Tensor = None,
        warn_on_empty: bool = True,
) -> float:
    if predicted_values.shape != target_values.shape:
        raise ValueError(
            f"The input tensors must have the same shape, but they have shapes "
            f"{predicted_values.shape} and {target_values.shape}."
        )

    if mask is None:
        mask = target_values != 0

    if mask.shape != target_values.shape:
        raise ValueError(
            f"The mask tensor must have the same shape as the input tensors, but it has shape {mask.shape}."
        )

    if (mask.sum() == 0).item():
        if warn_on_empty:
            warnings.warn("All target values are zero.")
        return 0.0

    target_values = torch.clamp(target_values, min=torch.finfo(target_values.dtype).eps)
    target_values_f = target_values.flatten(start_dim=1)
    predicted_values_f = predicted_values.flatten(start_dim=1)
    mask_f = mask.flatten(start_dim=1)
    abs_error = torch.abs(target_values_f[mask_f] - predicted_values_f[mask_f])
    relative_error = abs_error / target_values_f[mask_f]
    return torch.mean(relative_error).item()


class SMAPELoss(torch.nn.Module):
    def __init__(self, reduction: str = "mean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, predicted_values: torch.Tensor, target_values: torch.Tensor) -> torch.Tensor:
        denominator = (torch.abs(target_values) + torch.abs(predicted_values)) / 2
        diff = torch.zeros_like(denominator)
        mask = denominator != 0
        diff[mask] = torch.abs(target_values[mask] - predicted_values[mask]) / denominator[mask]

        if self.reduction == "mean":
            return torch.mean(diff)
        if self.reduction == "sum":
            return torch.sum(diff)
        if self.reduction == "none":
            return diff
        raise ValueError(f"Unsupported reduction: {self.reduction!r}")


def symmetric_mean_absolute_percentage_error(
        predicted_values: torch.Tensor,
        target_values: torch.Tensor,
) -> float:
    return SMAPELoss()(predicted_values, target_values).item()


def r2_score(
        predicted_values: torch.Tensor,
        target_values: torch.Tensor,
) -> float:
    if predicted_values.shape != target_values.shape:
        raise ValueError(
            f"The input tensors must have the same shape, but they have shapes "
            f"{predicted_values.shape} and {target_values.shape}."
        )

    target_values = target_values.float()
    predicted_values = predicted_values.float()
    residual_sum_squares = torch.sum((target_values - predicted_values) ** 2)
    total_sum_squares = torch.sum((target_values - target_values.mean()) ** 2)
    if total_sum_squares <= 0:
        return 0.0
    return (1.0 - residual_sum_squares / total_sum_squares).item()
