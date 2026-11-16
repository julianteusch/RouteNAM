from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from routenam.graph_data import SpatioTemporalGraphBatch


DistributionName = Literal[
    "normal",
    "gaussian",
    "student_t",
    "student-t",
    "poisson",
    "negative_binomial",
    "zinb",
    "zero_inflated_negative_binomial",
]
AggregationMode = Literal["mean", "dual"]
EvidencePooling = Literal["softmax"]


@dataclass(frozen=True)
class STGraphBEAMOutput:
    prediction: torch.Tensor
    distribution: torch.distributions.Distribution
    distribution_params: torch.Tensor
    concept_z: torch.Tensor
    concept_contributions: torch.Tensor
    lag_residual: torch.Tensor | None
    evidence_alpha: torch.Tensor
    evidence_edge_index: torch.Tensor
    epistemic: torch.Tensor
    aleatoric: torch.Tensor
    kl: torch.Tensor
    concept_posterior_loc: torch.Tensor | None = None
    concept_posterior_scale: torch.Tensor | None = None
    parent_entropy: torch.Tensor | None = None
    parent_effective_count: torch.Tensor | None = None
    parent_max_probability: torch.Tensor | None = None
    parent_edge_type_probability: torch.Tensor | None = None
    concept_kl: torch.Tensor | None = None
    edge_kl: torch.Tensor | None = None
    concept_kl_penalized: torch.Tensor | None = None
    edge_kl_penalized: torch.Tensor | None = None
    uncertainty_components: dict[str, torch.Tensor] | None = None
    persistence_residual: torch.Tensor | None = None
    persistence_link_contribution: torch.Tensor | None = None
    concept_component_loc: torch.Tensor | None = None
    concept_component_scale: torch.Tensor | None = None
    sampled_evidence: torch.Tensor | None = None
    evidence_edge_type: torch.Tensor | None = None
    evidence_route_weight: torch.Tensor | None = None


class BayesParam(nn.Module):
    def __init__(self, shape: tuple[int, ...], init_mu_std: float = 0.02, init_rho: float = -5.0):
        super().__init__()
        self.mu = nn.Parameter(torch.empty(*shape))
        self.rho = nn.Parameter(torch.full(shape, init_rho))
        self.force_posterior_sampling = False
        nn.init.normal_(self.mu, std=init_mu_std)

    def sigma(self) -> torch.Tensor:
        return F.softplus(self.rho) + 1e-8

    def sample(self, training: bool) -> torch.Tensor:
        if training or bool(getattr(self, "force_posterior_sampling", False)):
            return self.mu + torch.randn_like(self.mu) * self.sigma()
        return self.mu

    def kl(self, prior_std: float) -> torch.Tensor:
        prior_var = prior_std**2
        sigma2 = self.sigma() ** 2
        return 0.5 * ((sigma2 + self.mu**2) / prior_var - 1.0 - torch.log(sigma2 / prior_var + 1e-12)).sum()


class BayesLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.weight = BayesParam((in_features, out_features))
        self.bias = BayesParam((out_features,)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x @ self.weight.sample(self.training)
        if self.bias is not None:
            out = out + self.bias.sample(self.training)
        return out

    def output_variance(self, x: torch.Tensor) -> torch.Tensor:
        var = (x * x) @ (self.weight.sigma() ** 2)
        if self.bias is not None:
            var = var + self.bias.sigma() ** 2
        return var

    def kl(self, prior_std: float) -> torch.Tensor:
        kl = self.weight.kl(prior_std)
        if self.bias is not None:
            kl = kl + self.bias.kl(prior_std)
        return kl


class ZeroInflatedNegativeBinomial(torch.distributions.Distribution):
    """Zero-inflated NB2 count distribution parameterized by NB mean and zero logit."""

    arg_constraints: dict = {}
    has_rsample = False
    support = torch.distributions.constraints.nonnegative_integer

    def __init__(
        self,
        *,
        total_count: torch.Tensor,
        logits: torch.Tensor,
        zero_logits: torch.Tensor,
        validate_args: bool | None = None,
    ):
        self.total_count = total_count
        self.logits = logits
        self.zero_logits = zero_logits
        self.base_dist = torch.distributions.NegativeBinomial(total_count=total_count, logits=logits)
        batch_shape = torch.broadcast_shapes(self.base_dist.batch_shape, zero_logits.shape)
        super().__init__(batch_shape=batch_shape, validate_args=validate_args)

    @property
    def mean(self) -> torch.Tensor:
        zero_prob = torch.sigmoid(self.zero_logits)
        return (1.0 - zero_prob) * self.base_dist.mean

    @property
    def variance(self) -> torch.Tensor:
        zero_prob = torch.sigmoid(self.zero_logits)
        nb_mean = self.base_dist.mean
        return (1.0 - zero_prob) * self.base_dist.variance + zero_prob * (1.0 - zero_prob) * nb_mean.square()

    @property
    def zero_probability(self) -> torch.Tensor:
        zero = torch.zeros_like(self.base_dist.mean)
        return self.log_prob(zero).exp()

    def sample(self, sample_shape: torch.Size = torch.Size()) -> torch.Tensor:
        sample_shape = torch.Size(sample_shape)
        with torch.no_grad():
            shape = sample_shape + self.batch_shape
            zero_probability = torch.sigmoid(self.zero_logits).expand(shape)
            zero_mask = torch.rand(shape, device=self.zero_logits.device, dtype=self.zero_logits.dtype) < zero_probability
            base_sample = torch.broadcast_to(self.base_dist.sample(sample_shape), shape)
            return torch.where(zero_mask, torch.zeros_like(base_sample), base_sample)

    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        value = value.to(device=self.zero_logits.device, dtype=self.zero_logits.dtype).clamp_min(0.0)
        nb_log_prob = self.base_dist.log_prob(value)
        log_zero_gate = F.logsigmoid(self.zero_logits)
        log_count_gate = F.logsigmoid(-self.zero_logits)
        zero_log_prob = torch.logaddexp(log_zero_gate, log_count_gate + nb_log_prob)
        count_log_prob = log_count_gate + nb_log_prob
        return torch.where(value <= 0, zero_log_prob, count_log_prob)


class ConceptEffectNet(nn.Module):
    """One-dimensional additive concept effect ``g_k(z_k)``.

    A linear effect is often too restrictive for NAM-style models. A small
    one-dimensional MLP remains directly plottable and additive, but gives each
    concept enough capacity to represent threshold and saturation effects.
    """

    def __init__(
        self,
        out_features: int,
        *,
        in_features: int = 1,
        hidden_channels: int = 0,
        hidden_layers: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.in_features = int(in_features)
        self.hidden_channels = int(hidden_channels)
        self.hidden_layers = int(hidden_layers)
        self.dropout = nn.Dropout(dropout)

        if self.hidden_channels <= 0 or self.hidden_layers <= 0:
            self.hidden = nn.ModuleList()
            self.output = BayesLinear(self.in_features, out_features)
            return

        layers = [BayesLinear(self.in_features, self.hidden_channels)]
        for _ in range(self.hidden_layers - 1):
            layers.append(BayesLinear(self.hidden_channels, self.hidden_channels))
        self.hidden = nn.ModuleList(layers)
        self.output = BayesLinear(self.hidden_channels, out_features)

    def _hidden_forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.hidden:
            h = self.dropout(F.gelu(layer(h)))
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output(self._hidden_forward(x))

    def output_variance(self, x: torch.Tensor) -> torch.Tensor:
        return self.output.output_variance(self._hidden_forward(x))

    def kl(self, prior_std: float) -> torch.Tensor:
        kl = self.output.kl(prior_std)
        for layer in self.hidden:
            kl = kl + layer.kl(prior_std)
        return kl


class LagResidualHead(nn.Module):
    """Small residual head over explicit target-cell lag features.

    The head is intentionally separate from the graph concepts: its output can
    be reported as a lag/persistence correction, while the concept path remains
    additive and interpretable.
    """

    def __init__(self, in_features: int, hidden_channels: int = 0, dropout: float = 0.0):
        super().__init__()
        self.in_features = int(in_features)
        self.hidden_channels = int(hidden_channels)
        if self.in_features <= 0:
            self.net = None
        elif self.hidden_channels <= 0:
            self.net = nn.Linear(self.in_features, 1)
        else:
            self.net = nn.Sequential(
                nn.Linear(self.in_features, self.hidden_channels),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(self.hidden_channels, 1),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.net is None:
            return torch.zeros(x.size(0), 1, device=x.device, dtype=x.dtype)
        return self.net(x)


class VariationalGraphConv(nn.Module):
    def __init__(
        self,
        hidden_channels: int,
        num_edge_types: int = 3,
        dropout: float = 0.0,
        aggregation_mode: AggregationMode = "mean",
    ):
        super().__init__()
        if aggregation_mode not in {"mean", "dual"}:
            raise ValueError(f"Unsupported aggregation_mode: {aggregation_mode!r}")
        self.aggregation_mode = aggregation_mode
        self.message = BayesLinear(hidden_channels, hidden_channels, bias=False)
        update_in_features = hidden_channels * 2 if aggregation_mode == "mean" else hidden_channels * 3 + 1
        self.update = BayesLinear(update_in_features, hidden_channels)
        self.edge_type_gate = BayesParam((num_edge_types, hidden_channels))
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        edge_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        source, target = edge_index
        msg = self.message(h[source])
        gates = torch.sigmoid(self.edge_type_gate.sample(self.training))[edge_type]
        msg = msg * gates
        if edge_weight is None:
            edge_weight = torch.ones(msg.size(0), 1, device=h.device, dtype=h.dtype)
        else:
            edge_weight = edge_weight.to(device=h.device, dtype=h.dtype).view(-1, 1)
            edge_weight = edge_weight.clamp_min(0.0)
        msg = msg * edge_weight

        sum_agg = torch.zeros_like(h)
        sum_agg.index_add_(0, target, msg)
        degree = torch.zeros(h.size(0), 1, device=h.device, dtype=h.dtype)
        degree.index_add_(0, target, edge_weight)
        mean_agg = sum_agg / degree.clamp_min(1.0)

        if self.aggregation_mode == "dual":
            update_input = torch.cat((h, mean_agg, sum_agg, torch.log1p(degree)), dim=-1)
        else:
            update_input = torch.cat((h, mean_agg), dim=-1)
        out = self.update(update_input)
        return self.dropout(F.gelu(out)) + h

    def kl(self, prior_std: float) -> torch.Tensor:
        return self.message.kl(prior_std) + self.update.kl(prior_std) + self.edge_type_gate.kl(prior_std)


class STGraphBEAM(nn.Module):
    """GraphBEAM-style probabilistic concept model on a spatio-temporal graph.

    The input is a proper graph batch, not a single-cell tensor. Nodes represent
    cell-time observations; edges represent spatial adjacency, temporal links,
    and self evidence. Predictions are made for ``target_node_index`` nodes.
    """

    def __init__(
        self,
        *,
        in_features: int,
        num_concepts: int = 16,
        hidden_channels: int = 64,
        gnn_layers: int = 2,
        num_edge_types: int = 3,
        distribution: DistributionName = "negative_binomial",
        prior_std: float = 1.0,
        kl_weight: float = 1e-4,
        dropout: float = 0.0,
        effect_hidden_channels: int = 0,
        effect_layers: int = 1,
        lag_residual_features: int = 0,
        lag_residual_hidden_channels: int = 0,
        persistence_residual: bool = False,
        aggregation_mode: AggregationMode = "mean",
        evidence_pooling: EvidencePooling = "softmax",
    ):
        super().__init__()
        distribution = "zinb" if distribution == "zero_inflated_negative_binomial" else distribution
        distribution = "normal" if distribution == "gaussian" else distribution
        distribution = "student_t" if distribution == "student-t" else distribution
        if distribution not in {"normal", "student_t", "poisson", "negative_binomial", "zinb"}:
            raise ValueError(f"Unsupported distribution: {distribution!r}")
        if evidence_pooling != "softmax":
            raise ValueError(f"Unsupported evidence_pooling: {evidence_pooling!r}")

        self.in_features = int(in_features)
        self.num_concepts = int(num_concepts)
        self.hidden_channels = int(hidden_channels)
        self.num_edge_types = int(num_edge_types)
        self.distribution_name = distribution
        self.prior_std = float(prior_std)
        self.kl_weight = float(kl_weight)
        self.effect_hidden_channels = int(effect_hidden_channels)
        self.effect_layers = int(effect_layers)
        self.lag_residual_features = int(lag_residual_features)
        self.lag_residual_hidden_channels = int(lag_residual_hidden_channels)
        self.persistence_residual = bool(persistence_residual)
        self.aggregation_mode = aggregation_mode
        self.evidence_pooling = evidence_pooling

        self.input_projection = BayesLinear(self.in_features, self.hidden_channels)
        self.graph_layers = nn.ModuleList(
            [
                VariationalGraphConv(
                    hidden_channels=self.hidden_channels,
                    num_edge_types=self.num_edge_types,
                    dropout=dropout,
                    aggregation_mode=self.aggregation_mode,
                )
                for _ in range(max(1, int(gnn_layers)))
            ]
        )
        self.concept_scorer = BayesLinear(self.hidden_channels, self.num_concepts)
        self.evidence_edge_type_bias = nn.Parameter(torch.zeros(self.num_edge_types, self.num_concepts))
        output_params = 3 if distribution in {"zinb", "student_t"} else 2 if distribution in {"normal", "negative_binomial"} else 1
        self._initialize_concept_heads(output_params, dropout)
        self.bias = nn.Parameter(torch.zeros(output_params))
        self.lag_residual_head = LagResidualHead(
            self.lag_residual_features,
            hidden_channels=self.lag_residual_hidden_channels,
            dropout=dropout,
        )
        self.persistence_logit = nn.Parameter(torch.zeros(()))

    def _initialize_concept_heads(self, output_params, dropout):
        self.concept_heads = nn.ModuleList(
            [
                ConceptEffectNet(
                    output_params,
                    in_features=1,
                    hidden_channels=self.effect_hidden_channels,
                    hidden_layers=self.effect_layers,
                    dropout=dropout,
                )
                for _ in range(self.num_concepts)
            ]
        )
    @contextmanager
    def posterior_sampling(self, enabled: bool = True):
        """Temporarily draw posterior weight samples while the module stays in eval mode."""

        toggled: list[tuple[nn.Module, bool]] = []
        for module in self.modules():
            if hasattr(module, "force_posterior_sampling"):
                previous = bool(getattr(module, "force_posterior_sampling", False))
                toggled.append((module, previous))
                setattr(module, "force_posterior_sampling", bool(enabled))
        try:
            yield self
        finally:
            for module, previous in toggled:
                setattr(module, "force_posterior_sampling", previous)

    def forward(self, graph: SpatioTemporalGraphBatch) -> STGraphBEAMOutput:
        x = graph.node_features
        if x.dim() != 2:
            raise ValueError(f"Expected node_features [num_nodes, features], got {tuple(x.shape)}")
        if x.size(1) != self.in_features:
            raise ValueError(f"Expected {self.in_features} input features, got {x.size(1)}")
        if graph.edge_index.dim() != 2 or graph.edge_index.size(0) != 2:
            raise ValueError(f"Expected edge_index [2, num_edges], got {tuple(graph.edge_index.shape)}")

        edge_index = graph.edge_index.to(device=x.device, dtype=torch.long)
        edge_type = graph.edge_type.to(device=x.device, dtype=torch.long)
        edge_weight = graph.edge_weight.to(device=x.device, dtype=x.dtype) if graph.edge_weight is not None else None
        target_node_index = graph.target_node_index.to(device=x.device, dtype=torch.long)
        if int(edge_type.max().item()) >= self.num_edge_types:
            raise ValueError(
                "Graph contains edge types that the model was not initialized for: "
                f"max edge type {int(edge_type.max().item())}, model edge types "
                f"{self.num_edge_types}"
            )

        h = F.gelu(self.input_projection(x))
        for layer in self.graph_layers:
            h = layer(h, edge_index, edge_type, edge_weight=edge_weight)

        concept_scores = self.concept_scorer(h)
        concept_z, evidence_alpha, evidence_edge_index = self._pool_target_evidence(
            concept_scores=concept_scores,
            edge_index=edge_index,
            edge_type=edge_type,
            edge_weight=edge_weight,
            target_node_index=target_node_index,
        )

        params = self.bias.view(1, -1).expand(target_node_index.numel(), -1)
        epistemic = torch.zeros(target_node_index.numel(), device=x.device, dtype=x.dtype)
        contributions = []
        for concept_idx, concept_head in enumerate(self.concept_heads):
            zk = concept_z[:, concept_idx, :] if concept_z.dim() == 3 else concept_z[:, concept_idx : concept_idx + 1]
            contrib = concept_head(zk)
            params = params + contrib
            contributions.append(contrib)
            epistemic = epistemic + concept_head.output_variance(zk)[:, 0]
        concept_contributions = torch.stack(contributions, dim=1)

        lag_residual = self._lag_residual(graph, target_node_index.numel(), x.device, x.dtype)
        if lag_residual is not None:
            params = params.clone()
            params[:, 0] = params[:, 0] + lag_residual[:, 0]

        mean_residual = self._persistence_mean_residual(graph, target_node_index.numel(), x.device, x.dtype)
        distribution = self._make_distribution(params, mean_residual=mean_residual)
        prediction = distribution.mean
        aleatoric = distribution.variance.clamp(min=0.0, max=1e8)
        kl = self.kl_loss()
        return STGraphBEAMOutput(
            prediction=prediction,
            distribution=distribution,
            distribution_params=params,
            concept_z=concept_z,
            concept_contributions=concept_contributions,
            lag_residual=lag_residual,
            persistence_residual=mean_residual,
            evidence_alpha=evidence_alpha,
            evidence_edge_index=evidence_edge_index,
            epistemic=epistemic.clamp(min=0.0, max=1e8),
            aleatoric=aleatoric,
            kl=kl,
        )

    def nll(self, graph: SpatioTemporalGraphBatch, target: torch.Tensor | None = None) -> torch.Tensor:
        output = self.forward(graph)
        y = graph.target if target is None else target
        if y is None:
            raise ValueError("nll requires target or graph.target")
        y = y.to(device=output.prediction.device, dtype=output.prediction.dtype).reshape(output.prediction.shape)
        return -output.distribution.log_prob(y).mean() + output.kl

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        if "evidence_edge_type_bias" not in state_dict:
            state_dict = dict(state_dict)
            state_dict["evidence_edge_type_bias"] = torch.zeros_like(self.evidence_edge_type_bias)
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def kl_loss(self) -> torch.Tensor:
        kl = self.input_projection.kl(self.prior_std)
        for layer in self.graph_layers:
            kl = kl + layer.kl(self.prior_std)
        kl = kl + self.concept_scorer.kl(self.prior_std)
        for concept_head in self.concept_heads:
            kl = kl + concept_head.kl(self.prior_std)
        return self.kl_weight * kl

    def _make_distribution(
        self,
        params: torch.Tensor,
        *,
        mean_residual: torch.Tensor | None = None,
    ) -> torch.distributions.Distribution:
        if self.distribution_name == "normal":
            loc = params[:, 0]
            if mean_residual is not None:
                loc = loc + mean_residual
            scale = F.softplus(params[:, 1]) + 1e-4
            return torch.distributions.Normal(loc, scale)

        if self.distribution_name == "student_t":
            loc = params[:, 0]
            if mean_residual is not None:
                loc = loc + mean_residual
            scale = F.softplus(params[:, 1]) + 1e-4
            # Keep the first two moments finite while still allowing heavy tails.
            df = (2.05 + F.softplus(params[:, 2])).clamp_max(200.0)
            return torch.distributions.StudentT(df, loc=loc, scale=scale)

        if self.distribution_name == "poisson":
            rate = F.softplus(params[:, 0]) + 1e-6
            if mean_residual is not None:
                rate = rate + mean_residual
            return torch.distributions.Poisson(rate)

        mean = F.softplus(params[:, 0]) + 1e-6
        if mean_residual is not None:
            mean = mean + mean_residual
        total_count = F.softplus(params[:, 1]) + 1e-3
        if self.distribution_name == "negative_binomial":
            logits = torch.log(mean / total_count)
            return torch.distributions.NegativeBinomial(total_count=total_count, logits=logits)
        zero_logits = params[:, 2]
        count_gate = torch.sigmoid(-zero_logits).clamp_min(1e-4)
        component_mean = mean / count_gate
        logits = torch.log(component_mean / total_count)
        return ZeroInflatedNegativeBinomial(
            total_count=total_count,
            logits=logits,
            zero_logits=zero_logits,
        )

    def _lag_residual(
        self,
        graph: SpatioTemporalGraphBatch,
        num_targets: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        if self.lag_residual_features <= 0:
            return None
        if graph.target_lag_features is None:
            raise ValueError("lag_residual_features > 0 requires graph.target_lag_features")
        lag_features = graph.target_lag_features.to(device=device, dtype=dtype)
        if lag_features.size(0) != num_targets:
            raise ValueError(f"Expected {num_targets} lag feature rows, got {lag_features.size(0)}")
        if lag_features.size(1) < self.lag_residual_features:
            raise ValueError(
                f"Expected at least {self.lag_residual_features} lag features, got {lag_features.size(1)}"
            )
        return self.lag_residual_head(lag_features[:, : self.lag_residual_features])

    def _persistence_mean_residual(
        self,
        graph: SpatioTemporalGraphBatch,
        num_targets: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        if not self.persistence_residual:
            return None
        if graph.target_lag_features is None or graph.target_lag_features.size(1) < 1:
            raise ValueError("persistence_residual requires graph.target_lag_features with the last-demand column")
        lag_features = graph.target_lag_features.to(device=device, dtype=dtype)
        if lag_features.size(0) != num_targets:
            raise ValueError(f"Expected {num_targets} lag feature rows, got {lag_features.size(0)}")
        weight = torch.sigmoid(self.persistence_logit)
        return weight * lag_features[:, 0].clamp_min(0.0)

    def _pool_target_evidence(
        self,
        *,
        concept_scores: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        edge_weight: torch.Tensor | None,
        target_node_index: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        source, target = edge_index
        num_targets = target_node_index.numel()
        lookup = torch.full(
            (max(int(target.max().item()), int(target_node_index.max().item())) + 1,),
            -1,
            device=target.device,
            dtype=torch.long,
        )
        lookup[target_node_index] = torch.arange(num_targets, device=target.device, dtype=torch.long)
        local_target = lookup[target]
        evidence_mask = local_target >= 0
        evidence_sources = source[evidence_mask]
        evidence_targets = local_target[evidence_mask]
        evidence_edge_types = edge_type[evidence_mask]
        if edge_weight is None:
            all_weights = torch.ones(source.numel(), device=concept_scores.device, dtype=concept_scores.dtype)
        else:
            all_weights = edge_weight.to(device=concept_scores.device, dtype=concept_scores.dtype).view(-1).clamp_min(0.0)
        evidence_weights = all_weights[evidence_mask]

        if evidence_targets.numel() < num_targets:
            present = torch.zeros(num_targets, device=target.device, dtype=torch.bool)
            if evidence_targets.numel() > 0:
                present[evidence_targets] = True
            missing = torch.nonzero(~present, as_tuple=False).flatten()
            if missing.numel() > 0:
                evidence_sources = torch.cat((evidence_sources, target_node_index[missing]))
                evidence_targets = torch.cat((evidence_targets, missing))
                evidence_edge_types = torch.cat(
                    (
                        evidence_edge_types,
                        torch.zeros(missing.numel(), device=edge_type.device, dtype=torch.long),
                    )
                )
                evidence_weights = torch.cat(
                    (
                        evidence_weights,
                        torch.ones(missing.numel(), device=concept_scores.device, dtype=concept_scores.dtype),
                    )
                )

        scores = concept_scores[evidence_sources] + self.evidence_edge_type_bias[evidence_edge_types].to(
            device=concept_scores.device,
            dtype=concept_scores.dtype,
        )
        group_index = evidence_targets.view(-1, 1).expand(-1, scores.size(1))
        max_scores = torch.full(
            (num_targets, scores.size(1)),
            -torch.inf,
            device=scores.device,
            dtype=scores.dtype,
        )
        max_scores.scatter_reduce_(0, group_index, scores, reduce="amax", include_self=True)
        exp_scores = torch.exp(scores - max_scores[evidence_targets])
        normalizer = torch.zeros_like(max_scores)
        normalizer.scatter_add_(0, group_index, exp_scores)
        evidence_alpha = exp_scores / normalizer[evidence_targets].clamp_min(torch.finfo(scores.dtype).eps)
        pooled = torch.zeros_like(max_scores)
        pooled.scatter_add_(0, group_index, evidence_alpha * scores)
        concept_z = torch.sigmoid(pooled)
        evidence_edge_index = torch.stack((evidence_sources, evidence_targets), dim=0)
        return concept_z, evidence_alpha, evidence_edge_index
