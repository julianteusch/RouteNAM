from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from routenam.graph_data import SpatioTemporalGraphBatch

from .st_graphbeam import (
    AggregationMode,
    BayesParam,
    BayesLinear,
    DistributionName,
    EvidencePooling,
    STGraphBEAM,
    STGraphBEAMOutput,
)


@dataclass(frozen=True)
class _EvidenceRoutes:
    sources: torch.Tensor
    targets: torch.Tensor
    edge_types: torch.Tensor
    weights: torch.Tensor


@dataclass(frozen=True)
class _LatentBNState:
    concept_z: torch.Tensor
    concept_loc: torch.Tensor
    concept_scale: torch.Tensor
    component_loc: torch.Tensor
    component_scale: torch.Tensor
    evidence_alpha: torch.Tensor
    sampled_evidence: torch.Tensor | None
    evidence_edge_index: torch.Tensor
    evidence_edge_type: torch.Tensor
    evidence_route_weight: torch.Tensor
    parent_entropy: torch.Tensor
    parent_effective_count: torch.Tensor
    parent_max_probability: torch.Tensor
    parent_edge_type_probability: torch.Tensor
    latent_kl: torch.Tensor
    concept_kl: torch.Tensor
    edge_kl: torch.Tensor
    concept_kl_penalized: torch.Tensor
    edge_kl_penalized: torch.Tensor


def _grouped_gumbel_max(
    logits: torch.Tensor,
    group: torch.Tensor,
    num_groups: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return perturbed logits and exactly one hard route per group/concept."""

    gumbel = -torch.empty_like(logits).exponential_().log()
    perturbed = logits + gumbel
    group_index = group.view(-1, 1).expand_as(perturbed)
    maxima = torch.full(
        (num_groups, logits.size(1)),
        -torch.inf,
        device=logits.device,
        dtype=logits.dtype,
    )
    maxima.scatter_reduce_(
        0,
        group_index,
        perturbed,
        reduce="amax",
        include_self=True,
    )
    route_index = torch.arange(
        logits.size(0),
        device=logits.device,
        dtype=torch.long,
    ).view(-1, 1)
    candidate_index = torch.where(
        perturbed == maxima[group],
        route_index,
        torch.full_like(route_index, logits.size(0)),
    )
    selected_index = torch.full(
        (num_groups, logits.size(1)),
        logits.size(0),
        device=logits.device,
        dtype=torch.long,
    )
    selected_index.scatter_reduce_(
        0,
        group_index,
        candidate_index.expand_as(group_index),
        reduce="amin",
        include_self=True,
    )
    hard = (route_index == selected_index[group]).to(dtype=logits.dtype)
    return perturbed, hard


def _unbiased_empirical_crps(
    samples: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Estimate marginal CRPS from iid samples without a pairwise matrix."""

    if samples.dim() < 1 or samples.size(0) < 2:
        raise ValueError("CRPS requires at least two posterior-predictive samples")
    count = samples.size(0)
    sorted_samples = samples.sort(dim=0).values
    ranks = torch.arange(
        1,
        count + 1,
        device=samples.device,
        dtype=samples.dtype,
    ).view((count,) + (1,) * (samples.dim() - 1))
    pairwise_sum = ((2.0 * ranks - count - 1.0) * sorted_samples).sum(dim=0)
    return (samples - target).abs().mean(dim=0) - pairwise_sum / (count * (count - 1))


class STGraphBEAMBN(STGraphBEAM):
    """Amortized dynamic Bayesian-network variant of ST-GraphBEAM.

    The base ST-GraphBEAM computes deterministic softmax evidence weights and
    concept activations. This variant treats target-local parent/evidence
    choices and concept activations as latent variables:

    * q(E_{u->i,k} | X) is a categorical posterior over candidate source edges
      for target node i and concept k.
    * q(C_{i,k} | E, X) is a source-conditioned Gaussian posterior over
      continuous concept activations, so marginal q(C_{i,k}) is a finite
      Gaussian mixture.
    * p(Y_i | C_i, X_i) is the additive predictive CPD implemented by the
      inherited distributional head.

    Routing operates on relation-aware message-passed states. Non-curriculum
    training uses hard categorical route draws followed by reparameterized
    conditional Gaussian draws; deterministic passes use the exact
    finite-mixture mean. ``parent_temperature`` parameterizes the reported
    categorical route posterior and its KL. The optional Gumbel--Softmax
    backward surrogate uses unit relaxation temperature, so the posterior
    temperature is applied exactly once.
    """

    SEMANTICS_VERSION = 2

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
        kl_weight: float = 1e-6,
        dropout: float = 0.0,
        effect_hidden_channels: int = 0,
        effect_layers: int = 1,
        lag_residual_features: int = 0,
        lag_residual_hidden_channels: int = 0,
        persistence_residual: bool = False,
        aggregation_mode: AggregationMode = "mean",
        evidence_pooling: EvidencePooling = "softmax",
        concept_prior_std: float = 1.0,
        latent_kl_weight: float = 1e-3,
        concept_kl_weight: float | None = None,
        edge_kl_weight: float | None = None,
        edge_prior: str = "edge_weight",
        parent_temperature: float = 1.0,
        sample_parents: bool = False,
        concept_free_bits: float = 0.0,
        edge_free_bits: float = 0.0,
    ):
        super().__init__(
            in_features=in_features,
            num_concepts=num_concepts,
            hidden_channels=hidden_channels,
            gnn_layers=gnn_layers,
            num_edge_types=num_edge_types,
            distribution=distribution,
            prior_std=prior_std,
            kl_weight=kl_weight,
            dropout=dropout,
            effect_hidden_channels=effect_hidden_channels,
            effect_layers=effect_layers,
            lag_residual_features=lag_residual_features,
            lag_residual_hidden_channels=lag_residual_hidden_channels,
            persistence_residual=persistence_residual,
            aggregation_mode=aggregation_mode,
            evidence_pooling=evidence_pooling,
        )
        if edge_prior not in {"uniform", "edge_weight"}:
            raise ValueError(f"Unsupported edge_prior: {edge_prior!r}")
        if parent_temperature <= 0:
            raise ValueError("parent_temperature must be positive")

        self.concept_scorer = nn.Identity()
        self.parent_logit_scorer = BayesLinear(self.hidden_channels, self.num_concepts)
        self.concept_loc_scorer = BayesLinear(self.hidden_channels, self.num_concepts)
        self.concept_rho_scorer = BayesLinear(self.hidden_channels, self.num_concepts)
        self.parent_edge_type_bias = nn.Parameter(
            torch.zeros(self.num_edge_types, self.num_concepts)
        )

        self.concept_prior_std = float(concept_prior_std)
        self.latent_kl_weight = float(latent_kl_weight)
        self.concept_kl_weight = float(
            latent_kl_weight if concept_kl_weight is None else concept_kl_weight
        )
        self.edge_kl_weight = float(
            latent_kl_weight if edge_kl_weight is None else edge_kl_weight
        )
        self.edge_prior = str(edge_prior)
        self.parent_temperature = float(parent_temperature)
        self.sample_parents = bool(sample_parents)
        self.concept_free_bits = max(0.0, float(concept_free_bits))
        self.edge_free_bits = max(0.0, float(edge_free_bits))
        self.deterministic_latents = False
        self.force_posterior_sampling = False
        self.last_concept_kl = torch.tensor(0.0)
        self.last_edge_kl = torch.tensor(0.0)
        self.last_concept_kl_penalized = torch.tensor(0.0)
        self.last_edge_kl_penalized = torch.tensor(0.0)
        self._blocked_route_indices: tuple[int, ...] = ()
        self._blocked_route_concepts: tuple[int, ...] | None = None
        self._blocked_route_concept_pairs: tuple[tuple[int, int], ...] = ()
        self.register_buffer(
            "_bn_semantics_version",
            torch.tensor(self.SEMANTICS_VERSION, dtype=torch.int64),
            persistent=True,
        )

        # Start with a concentrated q(C|E,X), then let ELBO training widen it
        # when the data support posterior uncertainty.
        with torch.no_grad():
            if self.concept_rho_scorer.bias is not None:
                self.concept_rho_scorer.bias.mu.fill_(-3.0)
                self.concept_rho_scorer.bias.rho.fill_(-8.0)

    def forward(self, graph: SpatioTemporalGraphBatch) -> STGraphBEAMOutput:
        x = graph.node_features
        if x.dim() != 2:
            raise ValueError(
                f"Expected node_features [num_nodes, features], got {tuple(x.shape)}"
            )
        if x.size(1) != self.in_features:
            raise ValueError(
                f"Expected {self.in_features} input features, got {x.size(1)}"
            )
        if graph.edge_index.dim() != 2 or graph.edge_index.size(0) != 2:
            raise ValueError(
                f"Expected edge_index [2, num_edges], got {tuple(graph.edge_index.shape)}"
            )

        edge_index = graph.edge_index.to(device=x.device, dtype=torch.long)
        edge_type = graph.edge_type.to(device=x.device, dtype=torch.long)
        edge_weight = (
            graph.edge_weight.to(device=x.device, dtype=x.dtype)
            if graph.edge_weight is not None
            else None
        )
        target_node_index = graph.target_node_index.to(
            device=x.device, dtype=torch.long
        )
        if edge_type.numel() > 0 and int(edge_type.max().item()) >= self.num_edge_types:
            raise ValueError(
                "Graph contains edge types that the model was not initialized for: "
                f"max edge type {int(edge_type.max().item())}, model edge types {self.num_edge_types}"
            )

        node_h, value_h = self._encode_node_paths(graph, edge_index, edge_type, edge_weight)
        latent = self._infer_latent_bn_state(
            node_h=node_h,
            value_h=value_h,
            edge_index=edge_index,
            edge_type=edge_type,
            edge_weight=edge_weight,
            target_node_index=target_node_index,
        )

        params, epistemic, concept_contributions = self._concept_readout(latent)

        lag_residual = self._lag_residual(
            graph, target_node_index.numel(), x.device, x.dtype
        )
        if lag_residual is not None:
            params = params.clone()
            params[:, 0] = params[:, 0] + lag_residual[:, 0]

        persistence_link = self._persistence_mean_residual(
            graph,
            target_node_index.numel(),
            x.device,
            x.dtype,
        )
        persistence_effect = None
        if persistence_link is not None:
            distribution_without_persistence = self._make_distribution(params)
            params = params.clone()
            params[:, 0] = params[:, 0] + persistence_link
            distribution = self._make_distribution(params)
            persistence_effect = (
                distribution.mean - distribution_without_persistence.mean
            )
        else:
            distribution = self._make_distribution(params)
        prediction = distribution.mean
        aleatoric = distribution.variance.clamp(min=0.0, max=1e8)
        kl = self.kl_loss() + latent.latent_kl
        return STGraphBEAMOutput(
            prediction=prediction,
            distribution=distribution,
            distribution_params=params,
            concept_z=latent.concept_z,
            concept_contributions=concept_contributions,
            lag_residual=lag_residual,
            persistence_residual=persistence_effect,
            persistence_link_contribution=persistence_link,
            evidence_alpha=latent.evidence_alpha,
            evidence_edge_index=latent.evidence_edge_index,
            epistemic=epistemic.clamp(min=0.0, max=1e8),
            aleatoric=aleatoric,
            kl=kl,
            concept_posterior_loc=latent.concept_loc,
            concept_posterior_scale=latent.concept_scale,
            concept_component_loc=latent.component_loc,
            concept_component_scale=latent.component_scale,
            sampled_evidence=latent.sampled_evidence,
            evidence_edge_type=latent.evidence_edge_type,
            evidence_route_weight=latent.evidence_route_weight,
            parent_entropy=latent.parent_entropy,
            parent_effective_count=latent.parent_effective_count,
            parent_max_probability=latent.parent_max_probability,
            parent_edge_type_probability=latent.parent_edge_type_probability,
            concept_kl=latent.concept_kl.detach(),
            edge_kl=latent.edge_kl.detach(),
            concept_kl_penalized=latent.concept_kl_penalized.detach(),
            edge_kl_penalized=latent.edge_kl_penalized.detach(),
        )

    def _concept_readout(self, latent):
        params = self.bias.view(1, -1).expand(latent.concept_z.size(0), -1)
        epistemic = latent.concept_scale.square().sum(dim=1)
        contributions = []
        for concept_idx, concept_head in enumerate(self.concept_heads):
            zk = latent.concept_z[:, concept_idx : concept_idx + 1]
            contrib = concept_head(zk)
            params = params + contrib
            contributions.append(contrib)
            epistemic = epistemic + concept_head.output_variance(zk)[:, 0]
        return params, epistemic, torch.stack(contributions, dim=1)

    def _encode_nodes(self, graph, edge_index, edge_type, edge_weight):
        node_h = F.gelu(self.input_projection(graph.node_features))
        for layer in self.graph_layers:
            node_h = layer(node_h, edge_index, edge_type, edge_weight=edge_weight)
        return node_h

    def _encode_node_paths(self, graph, edge_index, edge_type, edge_weight):
        node_h = self._encode_nodes(graph, edge_index, edge_type, edge_weight)
        return node_h, node_h

    def _encoder_kl(self):
        kl = self.input_projection.kl(self.prior_std)
        for layer in self.graph_layers:
            kl = kl + layer.kl(self.prior_std)
        return kl

    def kl_loss(self) -> torch.Tensor:
        kl = self._encoder_kl()
        kl = kl + self.parent_logit_scorer.kl(self.prior_std)
        kl = kl + self.concept_loc_scorer.kl(self.prior_std)
        kl = kl + self.concept_rho_scorer.kl(self.prior_std)
        for concept_head in self.concept_heads:
            kl = kl + concept_head.kl(self.prior_std)
        return self.kl_weight * kl

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        version = state_dict.get("_bn_semantics_version")
        if version is None:
            raise RuntimeError(
                "This checkpoint predates ST-GraphBEAM-BN semantics v2 and cannot be "
                "silently loaded into the route-bottleneck finite-mixture model."
            )
        if int(torch.as_tensor(version).item()) != self.SEMANTICS_VERSION:
            raise RuntimeError(
                f"Unsupported ST-GraphBEAM-BN semantics version {int(torch.as_tensor(version).item())}; "
                f"expected {self.SEMANTICS_VERSION}."
            )
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    @contextmanager
    def route_intervention(
        self,
        blocked_route_indices: torch.Tensor | list[int] | tuple[int, ...] = (),
        *,
        concept_indices: torch.Tensor | list[int] | tuple[int, ...] | None = None,
        blocked_pairs: (
            torch.Tensor | list[tuple[int, int]] | tuple[tuple[int, int], ...] | None
        ) = None,
    ):
        """Temporarily remove routes inside the categorical bottleneck.

        Route indices refer to columns of ``output.evidence_edge_index``. The
        encoder and all unblocked route states remain unchanged; only posterior
        support is restricted and renormalized.
        """

        routes = torch.as_tensor(blocked_route_indices, dtype=torch.long).view(-1)
        next_routes = tuple(int(value) for value in routes.tolist())
        if concept_indices is None:
            next_concepts = None
        else:
            concepts = torch.as_tensor(concept_indices, dtype=torch.long).view(-1)
            next_concepts = tuple(int(value) for value in concepts.tolist())
        if blocked_pairs is None:
            next_pairs = ()
        else:
            pairs = torch.as_tensor(blocked_pairs, dtype=torch.long)
            if pairs.numel() == 0:
                pairs = pairs.reshape(0, 2)
            if pairs.dim() != 2 or pairs.size(1) != 2:
                raise ValueError("blocked_pairs must have shape [pairs, 2]")
            next_pairs = tuple(
                (int(route), int(concept)) for route, concept in pairs.tolist()
            )
        previous_routes = self._blocked_route_indices
        previous_concepts = self._blocked_route_concepts
        previous_pairs = self._blocked_route_concept_pairs
        self._blocked_route_indices = next_routes
        self._blocked_route_concepts = next_concepts
        self._blocked_route_concept_pairs = next_pairs
        try:
            yield self
        finally:
            self._blocked_route_indices = previous_routes
            self._blocked_route_concepts = previous_concepts
            self._blocked_route_concept_pairs = previous_pairs

    @contextmanager
    def latent_sampling(
        self, enabled: bool = True, *, sample_parents: bool | None = None
    ):
        previous_force = bool(getattr(self, "force_posterior_sampling", False))
        previous_sample_parents = bool(self.sample_parents)
        self.force_posterior_sampling = bool(enabled)
        if sample_parents is not None:
            self.sample_parents = bool(sample_parents)
        try:
            yield self
        finally:
            self.force_posterior_sampling = previous_force
            self.sample_parents = previous_sample_parents

    @contextmanager
    def parameter_sampling(self, enabled: bool = True):
        toggled: list[tuple[BayesParam, bool]] = []
        for module in self.modules():
            if isinstance(module, BayesParam):
                previous = bool(getattr(module, "force_posterior_sampling", False))
                toggled.append((module, previous))
                module.force_posterior_sampling = bool(enabled)
        try:
            yield self
        finally:
            for module, previous in toggled:
                module.force_posterior_sampling = previous

    @torch.no_grad()
    def posterior_predictive_components(
        self,
        graph: SpatioTemporalGraphBatch,
        *,
        sample_count: int = 32,
        return_draws: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Estimate total-variance terms and one-factor sensitivity diagnostics.

        The exact target-wise identity is estimated as expected conditional
        variance plus the variance of conditional means under joint posterior
        sampling. Latent-only and parameter-only mean variances are separate
        sensitivity experiments; interactions mean they are not additive parts
        of the joint term.

        Compatibility aliases retain the earlier result keys, but reports should
        use the explicit ``*_conditional_*`` names.
        """

        was_training = self.training
        self.eval()
        try:
            base = self(graph)
            count = max(2, int(sample_count))

            def _means(
                *, latent: bool, parameters: bool, draw_predictive: bool = False
            ) -> tuple[
                torch.Tensor,
                torch.Tensor,
                torch.Tensor | None,
                torch.Tensor | None,
            ]:
                means = []
                aleatoric = []
                draws = []
                zero_probabilities = []
                latent_context = self.latent_sampling(latent, sample_parents=latent)
                parameter_context = self.parameter_sampling(parameters)
                with latent_context:
                    with parameter_context:
                        for _ in range(count):
                            out = self(graph)
                            means.append(out.prediction.detach())
                            aleatoric.append(out.aleatoric.detach())
                            if draw_predictive:
                                draws.append(out.distribution.sample().detach())
                                zero_probabilities.append(
                                    out.distribution.log_prob(
                                        torch.zeros_like(out.prediction)
                                    )
                                    .exp()
                                    .detach()
                                )
                return (
                    torch.stack(means, dim=0),
                    torch.stack(aleatoric, dim=0),
                    torch.stack(draws, dim=0) if draws else None,
                    torch.stack(zero_probabilities, dim=0)
                    if zero_probabilities
                    else None,
                )

            latent_mean, _latent_aleatoric, _, _ = _means(
                latent=True, parameters=False
            )
            parameter_mean, _parameter_aleatoric, _, _ = _means(
                latent=False, parameters=True
            )
            full_mean, full_aleatoric, predictive_draws, zero_probabilities = _means(
                latent=True,
                parameters=True,
                draw_predictive=bool(return_draws),
            )
            expected_conditional = full_aleatoric.mean(dim=0)
            latent_only = latent_mean.var(dim=0, unbiased=True)
            parameter_only = parameter_mean.var(dim=0, unbiased=True)
            joint_mean = full_mean.var(dim=0, unbiased=True)
            components = {
                "single_forward_conditional_variance": base.aleatoric.detach(),
                "expected_conditional_variance": expected_conditional,
                "latent_only_conditional_mean_variance": latent_only,
                "parameter_only_conditional_mean_variance": parameter_only,
                "joint_conditional_mean_variance": joint_mean,
                "posterior_predictive_mean": full_mean.mean(dim=0),
                # Compatibility aliases for existing diagnostic consumers.
                "aleatoric": base.aleatoric.detach(),
                "expected_aleatoric": expected_conditional,
                "concept_parent_epistemic": latent_only,
                "parameter_epistemic": parameter_only,
                "full_epistemic": joint_mean,
            }
            components["posterior_predictive_variance"] = (
                expected_conditional + joint_mean
            ).clamp(min=0.0, max=1e8)
            if predictive_draws is not None and zero_probabilities is not None:
                components["posterior_predictive_draws"] = predictive_draws
                components["posterior_predictive_zero_probability"] = (
                    zero_probabilities.mean(dim=0)
                )
            return components
        finally:
            self.train(was_training)

    @torch.no_grad()
    def posterior_predictive_log_prob(
        self,
        graph: SpatioTemporalGraphBatch,
        target: torch.Tensor | None = None,
        *,
        sample_count: int = 32,
    ) -> torch.Tensor:
        """Estimate posterior-predictive log density with log-mean-exp."""

        y = graph.target if target is None else target
        if y is None:
            raise ValueError("posterior_predictive_log_prob requires a target")
        was_training = self.training
        self.eval()
        try:
            log_prob_samples = []
            with self.latent_sampling(True, sample_parents=True):
                with self.parameter_sampling(True):
                    for _ in range(max(2, int(sample_count))):
                        output = self(graph)
                        value = y.to(
                            device=output.prediction.device,
                            dtype=output.prediction.dtype,
                        ).reshape(output.prediction.shape)
                        log_prob_samples.append(output.distribution.log_prob(value))
            stacked = torch.stack(log_prob_samples, dim=0)
            return torch.logsumexp(stacked, dim=0) - torch.log(
                stacked.new_tensor(stacked.size(0))
            )
        finally:
            self.train(was_training)

    @torch.no_grad()
    def posterior_predictive_metrics(
        self,
        graph: SpatioTemporalGraphBatch,
        target: torch.Tensor | None = None,
        *,
        sample_count: int = 32,
        seed: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """Estimate marginal NLL and CRPS from shared stochastic forwards.

        Each forward independently samples the latent route/concept variables
        and Bayesian parameters. Its conditional density contributes to the
        log-mean-exp likelihood, and one conditional draw contributes to the
        unbiased empirical CRPS U-statistic.
        """

        y = graph.target if target is None else target
        if y is None:
            raise ValueError("posterior_predictive_metrics requires a target")
        count = int(sample_count)
        if count < 2:
            raise ValueError(
                "posterior-predictive metrics require at least two samples"
            )

        device = graph.node_features.device
        fork_devices: list[int] = []
        if device.type == "cuda":
            fork_devices.append(
                torch.cuda.current_device() if device.index is None else device.index
            )
        was_training = self.training
        with torch.random.fork_rng(devices=fork_devices, enabled=seed is not None):
            if seed is not None:
                torch.random.default_generator.manual_seed(int(seed))
                if device.type == "cuda":
                    generator = torch.Generator(device=device).manual_seed(int(seed))
                    torch.cuda.set_rng_state(generator.get_state(), device=device)
            self.eval()
            try:
                log_prob_samples = []
                predictive_samples = []
                with self.latent_sampling(True, sample_parents=True):
                    with self.parameter_sampling(True):
                        for _ in range(count):
                            output = self(graph)
                            value = y.to(
                                device=output.prediction.device,
                                dtype=output.prediction.dtype,
                            ).reshape(output.prediction.shape)
                            log_prob_samples.append(output.distribution.log_prob(value))
                            predictive_samples.append(output.distribution.sample())
                stacked_log_prob = torch.stack(log_prob_samples, dim=0)
                stacked_samples = torch.stack(predictive_samples, dim=0)
                marginal_log_prob = torch.logsumexp(stacked_log_prob, dim=0) - (
                    stacked_log_prob.new_tensor(count).log()
                )
                return {
                    "posterior_predictive_nll": -marginal_log_prob,
                    "posterior_predictive_crps": _unbiased_empirical_crps(
                        stacked_samples,
                        value,
                    ),
                }
            finally:
                self.train(was_training)

    def _infer_latent_bn_state(
        self,
        *,
        node_h: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        edge_weight: torch.Tensor | None,
        target_node_index: torch.Tensor,
        value_h: torch.Tensor | None = None,
    ) -> _LatentBNState:
        num_targets = target_node_index.numel()
        routes = self._build_evidence_routes(
            edge_index=edge_index,
            edge_type=edge_type,
            edge_weight=edge_weight,
            target_node_index=target_node_index,
            device=node_h.device,
            dtype=node_h.dtype,
        )
        route_h = node_h[routes.sources]
        parent_logits = self._parent_logits(route_h, routes)
        allowed_routes = self._route_allowed_mask(
            route_count=routes.sources.numel(),
            route_targets=routes.targets,
            num_targets=num_targets,
            device=node_h.device,
        )
        posterior_logits = parent_logits.masked_fill(~allowed_routes, -torch.inf)
        categorical_logits = posterior_logits / self.parent_temperature
        q_alpha = self._grouped_softmax(
            categorical_logits,
            routes.targets,
            num_targets,
        )

        route_values = route_h if value_h is None or value_h is node_h else value_h[routes.sources]
        component_loc = self.concept_loc_scorer(route_values)
        component_scale = F.softplus(self.concept_rho_scorer(route_values)) + 1e-3
        group_index = routes.targets.view(-1, 1).expand(-1, self.num_concepts)
        concept_loc, concept_scale = self._grouped_mixture_moments(
            q_alpha,
            component_loc,
            component_scale,
            routes.targets,
            num_targets,
        )

        use_latent_sampling = not bool(
            getattr(self, "deterministic_latents", False)
        ) and (self.training or bool(getattr(self, "force_posterior_sampling", False)))
        sampled_evidence = None
        if use_latent_sampling:
            forced_posterior_sample = bool(
                getattr(self, "force_posterior_sampling", False)
            )
            relaxation_temperature = (
                1.0
                if self.training and self.sample_parents and not forced_posterior_sample
                else None
            )
            route_weights, sampled_evidence = self._sample_grouped_routes(
                categorical_logits,
                routes.targets,
                num_targets,
                relaxation_temperature=relaxation_temperature,
            )
            selected_loc = torch.zeros_like(concept_loc)
            selected_scale = torch.zeros_like(concept_scale)
            selected_loc.scatter_add_(0, group_index, route_weights * component_loc)
            selected_scale.scatter_add_(0, group_index, route_weights * component_scale)
            concept_z = selected_loc + torch.randn_like(selected_loc) * selected_scale
        else:
            concept_z = concept_loc

        component_kl = self._normal_kl(component_loc, component_scale)
        concept_kl_terms = torch.zeros_like(concept_loc)
        concept_kl_terms.scatter_add_(0, group_index, q_alpha * component_kl)
        concept_kl = concept_kl_terms.mean()
        if self.concept_free_bits > 0.0:
            concept_kl_penalized = concept_kl_terms.clamp_min(
                self.concept_free_bits
            ).mean()
        else:
            concept_kl_penalized = concept_kl
        edge_kl = self._edge_kl(
            q_alpha,
            routes.targets,
            routes.weights,
            num_targets,
            allowed_routes,
        )
        edge_kl_penalized = (
            edge_kl.clamp_min(self.edge_free_bits)
            if self.edge_free_bits > 0.0
            else edge_kl
        )
        latent_kl = (
            self.concept_kl_weight * concept_kl_penalized
            + self.edge_kl_weight * edge_kl_penalized
        )
        self.last_concept_kl = concept_kl.detach()
        self.last_edge_kl = edge_kl.detach()
        self.last_concept_kl_penalized = concept_kl_penalized.detach()
        self.last_edge_kl_penalized = edge_kl_penalized.detach()
        parent_entropy, parent_effective_count, parent_max_probability = (
            self._parent_posterior_summaries(
                q_alpha,
                routes.targets,
                num_targets,
            )
        )
        parent_edge_type_probability = self._parent_edge_type_probability(
            q_alpha,
            routes.targets,
            routes.edge_types,
            num_targets,
        )
        return _LatentBNState(
            concept_z=concept_z,
            concept_loc=concept_loc,
            concept_scale=concept_scale,
            component_loc=component_loc,
            component_scale=component_scale,
            evidence_alpha=q_alpha,
            sampled_evidence=sampled_evidence,
            evidence_edge_index=torch.stack((routes.sources, routes.targets), dim=0),
            evidence_edge_type=routes.edge_types,
            evidence_route_weight=routes.weights,
            parent_entropy=parent_entropy,
            parent_effective_count=parent_effective_count,
            parent_max_probability=parent_max_probability,
            parent_edge_type_probability=parent_edge_type_probability,
            latent_kl=latent_kl,
            concept_kl=concept_kl,
            edge_kl=edge_kl,
            concept_kl_penalized=concept_kl_penalized,
            edge_kl_penalized=edge_kl_penalized,
        )

    def _persistence_mean_residual(
        self,
        graph: SpatioTemporalGraphBatch,
        num_targets: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        """Return the explicit latest-observation path for BN semantics v2."""

        if not self.persistence_residual:
            return None
        if graph.persistence_lag is None:
            raise ValueError(
                "BN-v2 persistence requires an explicit latest-observation persistence_lag"
            )
        lag = graph.persistence_lag.to(device=device, dtype=dtype).reshape(-1)
        if lag.size(0) != num_targets:
            raise ValueError(
                f"Expected {num_targets} persistence lag rows, got {lag.size(0)}"
            )
        if self.distribution_name in {
            "poisson",
            "negative_binomial",
            "zinb",
            "zero_inflated_negative_binomial",
        }:
            lag = lag.clamp_min(0.0)
        return torch.sigmoid(self.persistence_logit) * lag

    def _parent_logits(self, route_h, routes):
        return (
            self.parent_logit_scorer(route_h)
            + self.parent_edge_type_bias[routes.edge_types].to(
                device=route_h.device, dtype=route_h.dtype
            )
            + torch.log1p(routes.weights).view(-1, 1)
        )

    def _build_evidence_routes(
        self,
        *,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        edge_weight: torch.Tensor | None,
        target_node_index: torch.Tensor,
        device: torch.device,
        dtype: torch.dtype,
    ) -> _EvidenceRoutes:
        source, target = edge_index
        num_targets = target_node_index.numel()
        max_target = int(target.max().item()) if target.numel() > 0 else -1
        lookup = torch.full(
            (max(max_target, int(target_node_index.max().item())) + 1,),
            -1,
            device=target.device,
            dtype=torch.long,
        )
        lookup[target_node_index] = torch.arange(
            num_targets, device=target.device, dtype=torch.long
        )
        local_target = lookup[target]
        evidence_mask = local_target >= 0
        evidence_sources = source[evidence_mask]
        evidence_targets = local_target[evidence_mask]
        evidence_edge_types = edge_type[evidence_mask]
        if edge_weight is None:
            all_weights = torch.ones(source.numel(), device=device, dtype=dtype)
        else:
            all_weights = (
                edge_weight.to(device=device, dtype=dtype).view(-1).clamp_min(0.0)
            )
        evidence_weights = all_weights[evidence_mask]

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
                    torch.zeros(
                        missing.numel(), device=edge_type.device, dtype=torch.long
                    ),
                )
            )
            evidence_weights = torch.cat(
                (
                    evidence_weights,
                    torch.ones(missing.numel(), device=device, dtype=dtype),
                )
            )
        return _EvidenceRoutes(
            sources=evidence_sources,
            targets=evidence_targets,
            edge_types=evidence_edge_types,
            weights=evidence_weights,
        )

    def _route_allowed_mask(
        self,
        *,
        route_count: int,
        route_targets: torch.Tensor,
        num_targets: int,
        device: torch.device,
    ) -> torch.Tensor:
        allowed = torch.ones(
            route_count, self.num_concepts, device=device, dtype=torch.bool
        )
        if not self._blocked_route_indices and not self._blocked_route_concept_pairs:
            return allowed
        if self._blocked_route_indices:
            blocked = torch.as_tensor(
                self._blocked_route_indices, device=device, dtype=torch.long
            )
            if bool(((blocked < 0) | (blocked >= route_count)).any()):
                raise IndexError(f"Blocked route index outside [0, {route_count})")
            if self._blocked_route_concepts is None:
                allowed[blocked] = False
            else:
                concepts = torch.as_tensor(
                    self._blocked_route_concepts, device=device, dtype=torch.long
                )
                if bool(((concepts < 0) | (concepts >= self.num_concepts)).any()):
                    raise IndexError(
                        f"Blocked concept index outside [0, {self.num_concepts})"
                    )
                allowed[blocked.view(-1, 1), concepts.view(1, -1)] = False
        if self._blocked_route_concept_pairs:
            pairs = torch.as_tensor(
                self._blocked_route_concept_pairs, device=device, dtype=torch.long
            )
            if bool(((pairs[:, 0] < 0) | (pairs[:, 0] >= route_count)).any()):
                raise IndexError(f"Blocked route index outside [0, {route_count})")
            if bool(((pairs[:, 1] < 0) | (pairs[:, 1] >= self.num_concepts)).any()):
                raise IndexError(
                    f"Blocked concept index outside [0, {self.num_concepts})"
                )
            allowed[pairs[:, 0], pairs[:, 1]] = False
        support = torch.zeros(
            num_targets, self.num_concepts, device=device, dtype=torch.long
        )
        group_index = route_targets.view(-1, 1).expand(-1, self.num_concepts)
        support.scatter_add_(0, group_index, allowed.to(dtype=torch.long))
        if bool((support == 0).any()):
            raise ValueError(
                "A route intervention cannot remove every candidate for a target-concept pair"
            )
        return allowed

    def _sample_grouped_routes(
        self,
        logits: torch.Tensor,
        group: torch.Tensor,
        num_groups: int,
        *,
        relaxation_temperature: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Draw exact categorical routes with a straight-through gradient.

        The hard forward draw is Gumbel-max in both modes. By default the
        unperturbed categorical posterior supplies the straight-through
        surrogate. When requested, a temperature-controlled Gumbel--Softmax
        relaxation supplies only the backward surrogate.
        """

        perturbed, hard = _grouped_gumbel_max(logits, group, num_groups)
        if relaxation_temperature is None:
            surrogate = self._grouped_softmax(logits, group, num_groups)
        else:
            if relaxation_temperature <= 0.0:
                raise ValueError("relaxation_temperature must be positive")
            surrogate = self._grouped_softmax(
                perturbed / float(relaxation_temperature),
                group,
                num_groups,
            )
        straight_through = hard + (surrogate - surrogate.detach())
        return straight_through, hard.detach()

    def _normal_kl(self, loc: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        prior_var = self.concept_prior_std**2
        scale2 = scale.square()
        return 0.5 * (
            (scale2 + loc.square()) / prior_var
            - 1.0
            - torch.log(scale2 / prior_var + 1e-12)
        )

    @staticmethod
    def _grouped_mixture_moments(
        weights: torch.Tensor,
        component_loc: torch.Tensor,
        component_scale: torch.Tensor,
        group: torch.Tensor,
        num_groups: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        group_index = group.view(-1, 1).expand_as(weights)
        mixture_loc = torch.zeros(
            num_groups,
            weights.size(1),
            device=weights.device,
            dtype=weights.dtype,
        )
        mixture_loc.scatter_add_(0, group_index, weights * component_loc)
        mixture_variance = torch.zeros_like(mixture_loc)
        centered_loc = component_loc - mixture_loc[group]
        mixture_variance.scatter_add_(
            0,
            group_index,
            weights * (component_scale.square() + centered_loc.square()),
        )
        mixture_scale = mixture_variance.clamp_min(1e-8).sqrt()
        return mixture_loc, mixture_scale

    @staticmethod
    def _grouped_softmax(
        scores: torch.Tensor, group: torch.Tensor, num_groups: int
    ) -> torch.Tensor:
        group_index = group.view(-1, 1).expand(-1, scores.size(1))
        max_scores = torch.full(
            (num_groups, scores.size(1)),
            -torch.inf,
            device=scores.device,
            dtype=scores.dtype,
        )
        max_scores.scatter_reduce_(
            0, group_index, scores, reduce="amax", include_self=True
        )
        exp_scores = torch.exp(scores - max_scores[group])
        normalizer = torch.zeros_like(max_scores)
        normalizer.scatter_add_(0, group_index, exp_scores)
        return exp_scores / normalizer[group].clamp_min(torch.finfo(scores.dtype).eps)

    def _edge_kl(
        self,
        q_alpha: torch.Tensor,
        evidence_targets: torch.Tensor,
        evidence_weights: torch.Tensor,
        num_targets: int,
        allowed_routes: torch.Tensor,
    ) -> torch.Tensor:
        if self.edge_prior == "edge_weight":
            prior_logits = torch.log(
                evidence_weights.clamp_min(torch.finfo(q_alpha.dtype).eps)
            ).view(-1, 1)
            prior_logits = prior_logits.expand_as(q_alpha)
        else:
            prior_logits = torch.zeros_like(q_alpha)
        prior_logits = prior_logits.masked_fill(~allowed_routes, -torch.inf)
        prior = self._grouped_softmax(prior_logits, evidence_targets, num_targets)
        log_prior = prior.clamp_min(torch.finfo(q_alpha.dtype).eps).log()
        log_q = q_alpha.clamp_min(torch.finfo(q_alpha.dtype).eps).log()
        return (q_alpha * (log_q - log_prior)).sum() / max(
            num_targets * self.num_concepts, 1
        )

    def _parent_posterior_summaries(
        self,
        q_alpha: torch.Tensor,
        evidence_targets: torch.Tensor,
        num_targets: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        group_index = evidence_targets.view(-1, 1).expand(-1, self.num_concepts)
        log_q = q_alpha.clamp_min(torch.finfo(q_alpha.dtype).eps).log()
        entropy_terms = -(q_alpha * log_q)
        entropy = torch.zeros(
            num_targets, self.num_concepts, device=q_alpha.device, dtype=q_alpha.dtype
        )
        entropy.scatter_add_(0, group_index, entropy_terms)
        max_probability = torch.zeros_like(entropy)
        max_probability.scatter_reduce_(
            0, group_index, q_alpha, reduce="amax", include_self=True
        )
        return entropy, entropy.exp(), max_probability

    def _parent_edge_type_probability(
        self,
        q_alpha: torch.Tensor,
        evidence_targets: torch.Tensor,
        evidence_edge_types: torch.Tensor,
        num_targets: int,
    ) -> torch.Tensor:
        probs = torch.zeros(
            num_targets,
            self.num_concepts,
            self.num_edge_types,
            device=q_alpha.device,
            dtype=q_alpha.dtype,
        )
        for edge_type_idx in range(self.num_edge_types):
            mask = evidence_edge_types == edge_type_idx
            if not bool(mask.any()):
                continue
            group_index = (
                evidence_targets[mask].view(-1, 1).expand(-1, self.num_concepts)
            )
            probs[:, :, edge_type_idx].scatter_add_(0, group_index, q_alpha[mask])
        return probs


__all__ = ["STGraphBEAMBN"]
