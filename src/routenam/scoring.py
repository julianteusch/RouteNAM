"""Point and distributional scores used by the RouteNAM training scripts.

Point metrics (MAE, R^2, ...) are computed from the model's point forecast. The
Poisson/NB/Gaussian surrogate scores score a point forecast under a fixed
reference distribution; RouteNAM's own NLL and CRPS come from its learned
predictive distribution (see ``predictive_distribution_crps``).
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class PointMetrics:
    mse: float
    mae: float
    smape: float
    mre: float
    r2: float
    nll: float
    poisson_nll: float
    nb_nll: float
    gaussian_nll: float
    crps: float
    gaussian_crps: float

    def as_dict(self) -> dict[str, float]:
        return {
            "mse": self.mse,
            "mae": self.mae,
            "smape": self.smape,
            "mre": self.mre,
            "r2": self.r2,
            "nll": self.nll,
            "poisson_nll": self.poisson_nll,
            "nb_nll": self.nb_nll,
            "gaussian_nll": self.gaussian_nll,
            "crps": self.crps,
            "gaussian_crps": self.gaussian_crps,
        }


def split_citywide_inputs(inputs) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    if len(inputs) == 3:
        x_demand, x_supply, x_add = inputs
        return x_demand, x_supply, x_add, None
    if len(inputs) == 4:
        x_demand, x_supply, x_add, x_static = inputs
        return x_demand, x_supply, x_add, x_static
    raise ValueError(f"Expected citywide inputs with 3 or 4 tensors, got {len(inputs)}")


class MetricAccumulator:
    def __init__(self, *, nb_alpha: float | None = None, gaussian_sigma: float | None = None) -> None:
        self.mse_sum = 0.0
        self.mae_sum = 0.0
        self.smape_sum = 0.0
        self.mre_sum = 0.0
        self.poisson_nll_sum = 0.0
        self.nb_nll_sum = 0.0
        self.gaussian_nll_sum = 0.0
        self.gaussian_crps_sum = 0.0
        self.mre_count = 0
        self.value_count = 0
        self.residual_sum_squares = 0.0
        self.target_sum = 0.0
        self.target_sum_squares = 0.0
        self.target_count = 0
        self.nb_alpha = None if nb_alpha is None else max(float(nb_alpha), 0.0)
        self.gaussian_sigma = None if gaussian_sigma is None else max(float(gaussian_sigma), 1e-6)

    def update(self, prediction: torch.Tensor, target: torch.Tensor) -> None:
        prediction = prediction.detach().float().cpu().reshape(target.shape)
        target = target.detach().float().cpu()
        squared_error = (target - prediction) ** 2
        absolute_error = torch.abs(target - prediction)
        denominator = (torch.abs(target) + torch.abs(prediction)) / 2
        smape_values = torch.zeros_like(denominator)
        smape_mask = denominator != 0
        smape_values[smape_mask] = absolute_error[smape_mask] / denominator[smape_mask]
        mre_mask = target != 0
        if mre_mask.any():
            self.mre_sum += (absolute_error[mre_mask] / target[mre_mask].clamp_min(torch.finfo(target.dtype).eps)).sum().item()
            self.mre_count += int(mre_mask.sum().item())

        self.mse_sum += squared_error.sum().item()
        self.mae_sum += absolute_error.sum().item()
        self.smape_sum += smape_values.sum().item()
        poisson_nll = poisson_negative_log_likelihood(prediction, target)
        nb_nll = negative_binomial_negative_log_likelihood(prediction, target, self.nb_alpha)
        gaussian_nll = gaussian_negative_log_likelihood(prediction, target, self.gaussian_sigma)
        gaussian_crps_values = gaussian_crps(prediction, target, self.gaussian_sigma)
        self.poisson_nll_sum += poisson_nll.sum().item()
        self.nb_nll_sum += nb_nll.sum().item()
        self.gaussian_nll_sum += gaussian_nll.sum().item()
        self.gaussian_crps_sum += gaussian_crps_values.sum().item()
        self.value_count += target.numel()
        self.residual_sum_squares += squared_error.sum().item()
        self.target_sum += torch.sum(target).item()
        self.target_sum_squares += torch.sum(target ** 2).item()
        self.target_count += target.numel()

    def compute(self) -> PointMetrics:
        value_count = max(self.value_count, 1)
        total_sum_squares = self.target_sum_squares - (self.target_sum * self.target_sum / max(self.target_count, 1))
        r2 = 0.0 if total_sum_squares <= 0 else 1.0 - self.residual_sum_squares / total_sum_squares
        poisson_nll = self.poisson_nll_sum / value_count
        nb_nll = self.nb_nll_sum / value_count
        gaussian_nll = self.gaussian_nll_sum / value_count
        gaussian_crps_mean = self.gaussian_crps_sum / value_count
        return PointMetrics(
            mse=self.mse_sum / value_count,
            mae=self.mae_sum / value_count,
            smape=self.smape_sum / value_count,
            mre=0.0 if self.mre_count == 0 else self.mre_sum / self.mre_count,
            r2=r2,
            nll=gaussian_nll,
            poisson_nll=poisson_nll,
            nb_nll=nb_nll,
            gaussian_nll=gaussian_nll,
            crps=gaussian_crps_mean,
            gaussian_crps=gaussian_crps_mean,
        )


def poisson_negative_log_likelihood(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Poisson NLL for non-negative count-like targets and mean forecasts."""

    eps = torch.finfo(prediction.dtype).eps
    rate = prediction.clamp_min(eps)
    y = target.clamp_min(0.0)
    return rate - y * torch.log(rate) + torch.lgamma(y + 1.0)


def negative_binomial_negative_log_likelihood(
    prediction: torch.Tensor,
    target: torch.Tensor,
    alpha: float | None,
) -> torch.Tensor:
    """NB2 NLL with mean forecast and global overdispersion alpha.

    The variance is ``mu + alpha * mu**2``. If alpha is missing or effectively
    zero, the score falls back to Poisson NLL.
    """

    if alpha is None or alpha <= 1e-12:
        return poisson_negative_log_likelihood(prediction, target)
    eps = torch.finfo(prediction.dtype).eps
    mu = prediction.clamp_min(eps)
    y = target.clamp_min(0.0)
    total_count = torch.as_tensor(1.0 / alpha, dtype=mu.dtype, device=mu.device)
    log_total = torch.log(total_count)
    log_mu = torch.log(mu)
    log_denom = torch.log(total_count + mu)
    log_prob = (
        torch.lgamma(y + total_count)
        - torch.lgamma(total_count)
        - torch.lgamma(y + 1.0)
        + total_count * (log_total - log_denom)
        + y * (log_mu - log_denom)
    )
    return -log_prob


def gaussian_negative_log_likelihood(
    prediction: torch.Tensor,
    target: torch.Tensor,
    sigma: float | None,
) -> torch.Tensor:
    """Gaussian NLL with a constant train-split sigma.

    This matches the NAMLSS-style surrogate for mean-only point forecasts: the model
    provides only the location, while the dispersion is fixed to a constant
    estimated on the training targets.
    """

    if sigma is None:
        raise ValueError("gaussian sigma must be estimated from training data")
    sigma_tensor = torch.as_tensor(max(float(sigma), 1e-6), dtype=prediction.dtype, device=prediction.device)
    eps = torch.finfo(prediction.dtype).eps
    var = sigma_tensor.square().clamp_min(eps)
    return 0.5 * (((target - prediction) ** 2) / var + torch.log(2 * torch.pi * var))


def normal_crps(loc: torch.Tensor, scale: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Closed-form CRPS for a univariate Gaussian predictive distribution."""

    scale = scale.to(device=loc.device, dtype=loc.dtype).clamp_min(torch.finfo(loc.dtype).eps)
    target = target.to(device=loc.device, dtype=loc.dtype)
    z = (target - loc) / scale
    normal = torch.distributions.Normal(torch.zeros((), device=loc.device, dtype=loc.dtype), torch.ones((), device=loc.device, dtype=loc.dtype))
    return scale * (z * (2.0 * normal.cdf(z) - 1.0) + 2.0 * torch.exp(normal.log_prob(z)) - 1.0 / math.sqrt(math.pi))


def gaussian_crps(prediction: torch.Tensor, target: torch.Tensor, sigma: float | None) -> torch.Tensor:
    """Gaussian CRPS with a constant train-split sigma for mean-only point forecasts."""

    if sigma is None:
        raise ValueError("gaussian sigma must be estimated from training data")
    sigma_tensor = torch.as_tensor(max(float(sigma), 1e-6), dtype=prediction.dtype, device=prediction.device)
    return normal_crps(prediction, sigma_tensor.expand_as(prediction), target)


def predictive_distribution_crps(
    distribution: torch.distributions.Distribution,
    target: torch.Tensor,
    *,
    sample_count: int = 64,
) -> torch.Tensor:
    """CRPS for learned predictive distributions.

    Normal distributions use the exact closed form. Other distributions use the
    unbiased identity ``E|X-y| - 0.5 E|X-X'|`` with paired Monte Carlo samples.
    """

    if isinstance(distribution, torch.distributions.Normal):
        return normal_crps(distribution.loc, distribution.scale, target)
    samples = max(1, int(sample_count))
    target = target.to(dtype=distribution.mean.dtype, device=distribution.mean.device)
    x = distribution.sample((samples,))
    x_prime = distribution.sample((samples,))
    return (x - target).abs().mean(dim=0) - 0.5 * (x - x_prime).abs().mean(dim=0)
