from __future__ import annotations

import hashlib
import json

import pytest
import torch

from routenam.graph_data import SpatioTemporalGraphBatch
from routenam.models.st_graphbeam import BayesParam
from routenam.models.st_graphbeam_bn import (
    STGraphBEAMBN,
    _unbiased_empirical_crps,
)
from scripts.generate_od_graphbeam_case_study import (
    _checkpoint_is_bn,
    build_bn_v2_link_ledger,
    posterior_predictive_mc_components,
    select_case,
    split_test_windows,
    validate_bn_v2_checkpoint,
)


def _toy_graph(
    *, lag: float = 3.0, requires_grad: bool = False
) -> SpatioTemporalGraphBatch:
    node_features = torch.tensor([[-1.5], [0.25], [2.0]], dtype=torch.float32)
    node_features.requires_grad_(requires_grad)
    return SpatioTemporalGraphBatch(
        node_features=node_features,
        edge_index=torch.tensor([[0, 1, 2], [2, 2, 2]], dtype=torch.long),
        edge_type=torch.tensor([1, 1, 0], dtype=torch.long),
        edge_weight=torch.ones(3),
        target_node_index=torch.tensor([2], dtype=torch.long),
        num_edge_types=2,
        target=torch.tensor([1.25]),
        target_lag_features=torch.tensor([[lag, lag - 1.0, 1.0, lag - 0.5]]),
        persistence_lag=torch.tensor([lag]),
    )


def _model(
    *,
    distribution: str = "normal",
    num_concepts: int = 1,
    persistence: bool = False,
    edge_prior: str = "uniform",
    parent_temperature: float = 1.0,
    sample_parents: bool = False,
    lag_residual_features: int = 0,
) -> STGraphBEAMBN:
    model = STGraphBEAMBN(
        in_features=1,
        hidden_channels=2,
        gnn_layers=1,
        num_concepts=num_concepts,
        num_edge_types=2,
        distribution=distribution,
        lag_residual_features=lag_residual_features,
        persistence_residual=persistence,
        edge_prior=edge_prior,
        parent_temperature=parent_temperature,
        sample_parents=sample_parents,
        kl_weight=1e-5,
        concept_kl_weight=2e-3,
        edge_kl_weight=3e-3,
    )
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, BayesParam):
                module.rho.fill_(-30.0)
        model.input_projection.weight.mu.copy_(torch.tensor([[1.0, -0.5]]))
        model.input_projection.bias.mu.zero_()
        layer = model.graph_layers[0]
        layer.update.weight.mu.zero_()
        layer.update.bias.mu.zero_()
        model.parent_logit_scorer.weight.mu.copy_(
            torch.tensor([[0.7], [0.2]]).expand(-1, num_concepts)
        )
        model.parent_logit_scorer.bias.mu.zero_()
        model.concept_loc_scorer.weight.mu.copy_(
            torch.tensor([[1.0], [0.5]]).expand(-1, num_concepts)
        )
        model.concept_loc_scorer.bias.mu.zero_()
        model.concept_rho_scorer.weight.mu.zero_()
        model.concept_rho_scorer.bias.mu.fill_(-2.0)
        model.parent_edge_type_bias.zero_()
        for head in model.concept_heads:
            head.output.weight.mu.zero_()
            head.output.weight.mu[0, 0] = 1.0
            if head.output.bias is not None:
                head.output.bias.mu.zero_()
        model.bias.zero_()
    return model


def test_grouped_finite_mixture_moments_match_closed_form_and_gradients():
    weights = torch.tensor([[0.25, 0.8], [0.75, 0.2]], dtype=torch.float64)
    loc = torch.tensor(
        [[-4.0, 2.0], [4.0, -3.0]], dtype=torch.float64, requires_grad=True
    )
    scale = torch.tensor(
        [[0.2, 0.5], [0.3, 1.5]], dtype=torch.float64, requires_grad=True
    )
    group = torch.tensor([0, 0], dtype=torch.long)

    mixture_loc, mixture_scale = STGraphBEAMBN._grouped_mixture_moments(
        weights,
        loc,
        scale,
        group,
        1,
    )
    expected_loc = (weights * loc).sum(dim=0, keepdim=True)
    expected_var = (weights * (scale.square() + loc.square())).sum(
        dim=0, keepdim=True
    ) - expected_loc.square()
    assert torch.allclose(mixture_loc, expected_loc, atol=1e-12, rtol=1e-12)
    assert torch.allclose(mixture_scale.square(), expected_var, atol=1e-12, rtol=1e-12)

    (mixture_loc.sum() + mixture_scale.sum()).backward()
    assert (
        loc.grad is not None
        and torch.isfinite(loc.grad).all()
        and torch.count_nonzero(loc.grad)
    )
    assert (
        scale.grad is not None
        and torch.isfinite(scale.grad).all()
        and torch.count_nonzero(scale.grad)
    )


def test_grouped_mixture_variance_is_stable_under_large_location_offsets():
    weights = torch.tensor([[0.5], [0.5]], dtype=torch.float32)
    loc = torch.tensor([[10_000.0], [10_001.0]], dtype=torch.float32)
    scale = torch.tensor([[0.1], [0.1]], dtype=torch.float32)
    group = torch.tensor([0, 0], dtype=torch.long)
    mixture_loc, mixture_scale = STGraphBEAMBN._grouped_mixture_moments(
        weights,
        loc,
        scale,
        group,
        1,
    )
    assert mixture_loc.item() == pytest.approx(10_000.5)
    assert mixture_scale.square().item() == pytest.approx(0.26, abs=1e-6)


def test_hard_grouped_samples_follow_the_categorical_mixture_not_a_matched_gaussian():
    concept_count = 20_000
    model = _model()
    model.num_concepts = concept_count
    probability = torch.tensor([0.3, 0.7])
    logits = probability.log().view(2, 1).expand(2, concept_count)
    group = torch.tensor([0, 0], dtype=torch.long)

    torch.manual_seed(17)
    _, hard = model._sample_grouped_routes(logits, group, 1)
    assert torch.allclose(hard.sum(dim=0), torch.ones(concept_count))
    first_frequency = float(hard[0].mean())
    assert first_frequency == pytest.approx(0.3, abs=0.015)

    component_means = torch.tensor([-4.0, 4.0]).view(2, 1)
    selected_means = (hard * component_means).sum(dim=0)
    assert set(selected_means.unique().tolist()) == {-4.0, 4.0}
    assert not bool(((selected_means > -3.0) & (selected_means < 3.0)).any())


def test_categorical_then_gaussian_samples_match_finite_mixture_moments():
    sample_count = 100_000
    model = _model()
    weights = torch.tensor([0.2, 0.8])
    logits = weights.log().view(2, 1).expand(2, sample_count)
    group = torch.tensor([0, 0], dtype=torch.long)
    component_loc = torch.tensor([-3.0, 2.0]).view(2, 1)
    component_scale = torch.tensor([0.5, 1.5]).view(2, 1)

    torch.manual_seed(2027)
    route_weights, _ = model._sample_grouped_routes(logits, group, 1)
    selected_loc = (route_weights.detach() * component_loc).sum(dim=0)
    selected_scale = (route_weights.detach() * component_scale).sum(dim=0)
    samples = selected_loc + torch.randn_like(selected_loc) * selected_scale

    expected_mean = (weights * component_loc[:, 0]).sum()
    expected_variance = (
        weights * (component_scale[:, 0].square() + component_loc[:, 0].square())
    ).sum() - expected_mean.square()
    assert samples.mean().item() == pytest.approx(expected_mean.item(), abs=0.03)
    assert samples.var(unbiased=False).item() == pytest.approx(
        expected_variance.item(), abs=0.08
    )


def test_reported_routing_uses_temperature_and_mixture_moments_are_exact():
    graph = _toy_graph()
    model = _model(parent_temperature=0.5)
    fixed_logits = torch.tensor([[0.0], [1.0], [2.0]])
    model.parent_logit_scorer.forward = lambda route_h: fixed_logits.to(route_h)  # type: ignore[method-assign]
    model.eval()

    cold = model(graph)
    expected = torch.softmax(fixed_logits[:, 0] / 0.5, dim=0)
    assert torch.allclose(cold.evidence_alpha[:, 0], expected)
    assert cold.concept_component_loc is not None
    assert cold.concept_component_scale is not None
    expected_loc = (expected * cold.concept_component_loc[:, 0]).sum()
    expected_var = (
        expected
        * (
            cold.concept_component_scale[:, 0].square()
            + cold.concept_component_loc[:, 0].square()
        )
    ).sum() - expected_loc.square()
    assert torch.allclose(cold.concept_posterior_loc[0, 0], expected_loc)
    assert torch.allclose(
        cold.concept_posterior_scale[0, 0].square(), expected_var, atol=1e-6
    )

    model.parent_temperature = 2.0
    warm = model(graph)
    warm_expected = torch.softmax(fixed_logits[:, 0] / 2.0, dim=0)
    assert torch.allclose(warm.evidence_alpha[:, 0], warm_expected)
    assert not torch.equal(warm.concept_posterior_loc, cold.concept_posterior_loc)
    assert not torch.equal(warm.concept_posterior_scale, cold.concept_posterior_scale)
    assert not torch.equal(warm.parent_entropy, cold.parent_entropy)
    assert not torch.equal(warm.edge_kl, cold.edge_kl)


def test_parent_temperature_changes_only_the_optional_gumbel_backward_relaxation():
    model = _model(num_concepts=2)
    group = torch.tensor([0, 0], dtype=torch.long)
    values = torch.tensor([[1.0, -2.0], [3.0, 4.0]])

    cold_logits = torch.tensor([[-0.5, 0.25], [0.75, -1.0]], requires_grad=True)
    torch.manual_seed(91)
    cold, cold_hard = model._sample_grouped_routes(
        cold_logits,
        group,
        1,
        relaxation_temperature=0.2,
    )
    (cold * values).sum().backward()
    cold_grad = cold_logits.grad.detach().clone()

    warm_logits = cold_logits.detach().clone().requires_grad_(True)
    torch.manual_seed(91)
    warm, warm_hard = model._sample_grouped_routes(
        warm_logits,
        group,
        1,
        relaxation_temperature=2.0,
    )
    (warm * values).sum().backward()

    assert torch.equal(cold_hard, warm_hard)
    assert torch.equal(cold.detach(), cold_hard)
    assert torch.equal(warm.detach(), warm_hard)
    assert not torch.allclose(cold_grad, warm_logits.grad)


def test_hierarchical_concept_and_route_kl_match_manual_formula():
    model = _model(edge_prior="uniform")
    model.eval()
    output = model(_toy_graph())
    assert output.concept_component_loc is not None
    assert output.concept_component_scale is not None

    component_kl = model._normal_kl(
        output.concept_component_loc, output.concept_component_scale
    )
    expected_concept_kl = (output.evidence_alpha * component_kl).sum()
    assert torch.allclose(output.concept_kl, expected_concept_kl)

    q = output.evidence_alpha[:, 0]
    expected_edge_kl = (q * (q.log() + torch.log(torch.tensor(3.0)))).sum()
    assert torch.allclose(output.edge_kl, expected_edge_kl, atol=1e-6)


def test_route_metadata_is_aligned_without_ambiguous_edge_rematching():
    model = _model()
    model.eval()
    output = model(_toy_graph())
    assert output.evidence_edge_type is not None
    assert output.evidence_route_weight is not None
    assert torch.equal(output.evidence_edge_type, torch.tensor([1, 1, 0]))
    assert torch.equal(output.evidence_route_weight, torch.ones(3))
    assert output.evidence_edge_index.size(1) == output.evidence_edge_type.numel()


def test_route_intervention_removes_encoded_route_support_with_exact_renormalization():
    model = _model()
    model.eval()
    graph = _toy_graph()

    unblocked = model(graph)
    with model.route_intervention([0]):
        blocked = model(graph)
        assert blocked.evidence_alpha[0, 0].item() == 0.0
        assert torch.allclose(blocked.evidence_alpha[:, 0].sum(), torch.tensor(1.0))

    assert not torch.allclose(unblocked.prediction, blocked.prediction)
    assert model._blocked_route_indices == ()


def test_route_intervention_rejects_removing_all_support_and_restores_nested_state():
    model = _model(num_concepts=2)
    graph = _toy_graph()
    with pytest.raises(ValueError, match="every candidate"):
        with model.route_intervention([0, 1, 2]):
            model(graph)
    assert model._blocked_route_indices == ()

    with pytest.raises(ValueError, match="shape"):
        with model.route_intervention([0], blocked_pairs=[(0, 0, 1)]):
            pass
    assert model._blocked_route_indices == ()
    assert model._blocked_route_concept_pairs == ()

    with model.route_intervention([0], concept_indices=[0]):
        assert model._blocked_route_indices == (0,)
        with model.route_intervention([1], concept_indices=[1]):
            assert model._blocked_route_indices == (1,)
        assert model._blocked_route_indices == (0,)
    assert model._blocked_route_indices == ()

    with model.route_intervention(blocked_pairs=[(0, 0), (1, 1)]):
        output = model(graph)
        assert output.evidence_alpha[0, 0].item() == 0.0
        assert output.evidence_alpha[1, 1].item() == 0.0
        assert output.evidence_alpha[0, 1].item() > 0.0
        assert output.evidence_alpha[1, 0].item() > 0.0
    assert model._blocked_route_concept_pairs == ()


def test_empty_edge_graph_uses_one_fallback_route_per_target():
    graph = _toy_graph()
    empty_graph = SpatioTemporalGraphBatch(
        node_features=graph.node_features,
        edge_index=torch.empty((2, 0), dtype=torch.long),
        edge_type=torch.empty((0,), dtype=torch.long),
        edge_weight=torch.empty((0,)),
        target_node_index=graph.target_node_index,
        num_edge_types=graph.num_edge_types,
        target=graph.target,
        target_lag_features=graph.target_lag_features,
        persistence_lag=graph.persistence_lag,
    )
    model = _model()
    model.eval()
    output = model(empty_graph)
    assert torch.isfinite(output.prediction).all()
    assert torch.equal(output.evidence_edge_index, torch.tensor([[2], [0]]))
    assert torch.equal(output.evidence_edge_type, torch.tensor([0]))
    assert torch.equal(output.evidence_route_weight, torch.tensor([1.0]))


def test_stochastic_forward_draws_one_route_and_conditional_gaussian_reproducibly():
    model = _model(num_concepts=8, sample_parents=True)
    graph = _toy_graph()
    model.train()

    torch.manual_seed(123)
    first = model(graph)
    torch.manual_seed(123)
    replay = model(graph)
    next_draw = model(graph)
    assert first.sampled_evidence is not None
    assert torch.allclose(first.sampled_evidence.sum(dim=0), torch.ones(8))
    assert torch.equal(first.sampled_evidence, replay.sampled_evidence)
    assert torch.equal(first.concept_z, replay.concept_z)
    assert not torch.equal(replay.concept_z, next_draw.concept_z)

    model.eval()
    deterministic = model(graph)
    assert deterministic.sampled_evidence is None
    assert torch.equal(deterministic.concept_z, deterministic.concept_posterior_loc)


def test_sample_parents_false_uses_exact_categorical_mixture_draws_during_training():
    model = _model(num_concepts=4, sample_parents=False)
    graph = _toy_graph()
    model.train()

    torch.manual_seed(37)
    first = model(graph)
    torch.manual_seed(37)
    replay = model(graph)
    next_draw = model(graph)
    assert first.sampled_evidence is not None
    assert torch.equal(first.sampled_evidence, replay.sampled_evidence)
    assert torch.equal(first.concept_z, replay.concept_z)
    assert not torch.equal(replay.concept_z, next_draw.concept_z)
    assert not torch.equal(first.concept_z, first.concept_posterior_loc)


@pytest.mark.parametrize("sample_parents", [False, True])
def test_bn_nll_backward_reaches_every_new_model_path_with_finite_gradients(
    sample_parents: bool,
):
    model = _model(
        num_concepts=3,
        persistence=True,
        sample_parents=sample_parents,
    )
    model.train()
    graph = _toy_graph(lag=2.0)
    output = model(graph)
    target = graph.target.to(output.prediction)
    loss = -output.distribution.log_prob(target).mean() + output.kl
    loss.backward()

    parameters = {
        "route": model.parent_logit_scorer.weight.mu,
        "location": model.concept_loc_scorer.weight.mu,
        "scale": model.concept_rho_scorer.weight.mu,
        "effect": model.concept_heads[0].output.weight.mu,
        "persistence": model.persistence_logit,
    }
    for name, parameter in parameters.items():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert torch.count_nonzero(parameter.grad), name


@pytest.mark.parametrize(
    "distribution",
    ["normal", "student_t", "poisson", "negative_binomial", "zinb"],
)
def test_bn_persistence_is_part_of_the_complete_link_parameter(distribution: str):
    model = _model(distribution=distribution, num_concepts=2, persistence=True)
    model.eval()
    graph = _toy_graph(lag=4.0)
    output = model(graph)
    assert output.persistence_link_contribution is not None
    assert output.persistence_residual is not None

    params_without_persistence = model.bias.view(
        1, -1
    ) + output.concept_contributions.sum(dim=1)
    expected_params = params_without_persistence.clone()
    expected_params[:, 0] += output.persistence_link_contribution
    assert torch.allclose(output.distribution_params, expected_params)

    reconstructed = model._make_distribution(output.distribution_params)
    base = model._make_distribution(params_without_persistence)
    assert torch.allclose(reconstructed.mean, output.prediction)
    assert torch.allclose(output.persistence_residual, reconstructed.mean - base.mean)


def test_bn_persistence_clamps_negative_lag_and_is_not_double_added():
    model = _model(distribution="negative_binomial", persistence=True)
    model.eval()
    output = model(_toy_graph(lag=-5.0))
    assert torch.equal(
        output.persistence_link_contribution, torch.zeros_like(output.prediction)
    )
    assert torch.equal(output.persistence_residual, torch.zeros_like(output.prediction))
    assert torch.allclose(
        model._make_distribution(output.distribution_params).mean, output.prediction
    )


@pytest.mark.parametrize("distribution", ["normal", "student_t"])
def test_bn_continuous_persistence_preserves_signed_latest_lag(distribution: str):
    model = _model(distribution=distribution, persistence=True)
    model.eval()
    output = model(_toy_graph(lag=-5.0))
    expected = torch.sigmoid(model.persistence_logit) * -5.0
    assert torch.allclose(output.persistence_link_contribution, expected.expand(1))
    assert output.persistence_link_contribution.item() < 0.0


def test_bn_case_report_link_ledger_closes_all_likelihood_parameters():
    model = _model(
        distribution="zinb",
        num_concepts=3,
        persistence=True,
        lag_residual_features=2,
    )
    with torch.no_grad():
        for concept_idx, head in enumerate(model.concept_heads, start=1):
            head.output.bias.mu.fill_(0.25 * concept_idx)
    model.eval()
    output = model(_toy_graph(lag=5.0))
    ledger = build_bn_v2_link_ledger(model, output, target_node=0)
    assert ledger["closure_max_abs"] <= 1e-6
    assert torch.allclose(
        torch.as_tensor(ledger["reconstructed"]),
        output.distribution_params[0].detach().cpu(),
    )
    assert float(ledger["persistence_mean_effect"]) == pytest.approx(
        float(output.persistence_residual[0].detach())
    )
    raw_bias = torch.as_tensor(ledger["raw_bias"])
    effective_bias = torch.as_tensor(ledger["bias"])
    raw_concept = torch.as_tensor(ledger["raw_concept"])
    centered_concept = torch.as_tensor(ledger["concept"])
    assert not torch.equal(raw_concept, centered_concept)
    assert torch.allclose(
        raw_bias + raw_concept.sum(dim=0),
        effective_bias + centered_concept.sum(dim=0),
    )


def test_case_report_validates_the_exact_bn_v2_graph_artifact(tmp_path):
    model = _model()
    graph_path = tmp_path / "graph.npz"
    graph_path.write_bytes(b"exact graph")
    params = {
        "model_variant": "bn",
        "seed": 42,
        "graph_path": str(graph_path.resolve()),
    }
    checkpoint = {
        "artifact_schema": "st_graphbeam_bn_v2",
        "bn_semantics_version": 2,
        "model_variant": "bn",
        "model_class": "STGraphBEAMBN",
        "float32_matmul_precision": "high",
        "parent_temperature_active": True,
        "parent_temperature_role": "categorical_posterior",
        "gumbel_relaxation_temperature": 1.0,
        "nll_estimator": "posterior_predictive_shared_mc_logmeanexp",
        "crps_estimator": "posterior_predictive_shared_mc_u_statistic",
        "conditional_nll_field": "conditional_nll",
        "conditional_crps_field": "conditional_crps",
        "validation_nll_estimator": "deterministic_latent_mean_conditional",
        "early_stop_score_field": "conditional_nll",
        "marginal_nll_field": "nll",
        "marginal_crps_field": "crps",
        "posterior_predictive_nll_alias": "posterior_predictive_nll",
        "posterior_predictive_crps_alias": "posterior_predictive_crps",
        "total_variance_estimator": (
            "mc_expected_conditional_plus_unbiased_joint_conditional_mean_variance"
        ),
        "posterior_predictive_samples": 4,
        "final_metrics": {
            "nll": 1.25,
            "posterior_predictive_nll": 1.25,
            "conditional_nll": 1.5,
            "crps": 0.35,
            "posterior_predictive_crps": 0.35,
            "conditional_crps": 0.4,
        },
        "seed": 42,
        "graph_path": str(graph_path.resolve()),
        "graph_sha256": hashlib.sha256(b"exact graph").hexdigest(),
        "config_sha256": hashlib.sha256(
            json.dumps(
                params,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest(),
        "args": params,
        "state_dict": {"_bn_semantics_version": torch.tensor(2)},
    }
    validate_bn_v2_checkpoint(checkpoint, model, graph_path)

    checkpoint["graph_sha256"] = "0" * 64
    with pytest.raises(RuntimeError, match="graph hash"):
        validate_bn_v2_checkpoint(checkpoint, model, graph_path)


def test_case_report_treats_top_level_bn_v2_markers_as_bn_and_fails_closed(tmp_path):
    graph_path = tmp_path / "graph.npz"
    graph_path.write_bytes(b"graph")
    checkpoint = {
        "artifact_schema": "st_graphbeam_bn_v2",
        "state_dict": {},
    }
    assert _checkpoint_is_bn(checkpoint, {})
    with pytest.raises(RuntimeError, match="Not a validated BN-v2 checkpoint"):
        validate_bn_v2_checkpoint(checkpoint, _model(), graph_path)


def test_case_report_reconstructs_checkpoint_split_and_selects_without_outcomes():
    split = split_test_windows(
        type("Store", (), {"bins": 100})(),
        {
            "timesteps": 4,
            "predict_ahead": 0,
            "train_fraction": 0.70,
            "valid_fraction": 0.15,
            "split_gap_windows": 2,
        },
    )
    assert split.tolist() == list(range(85, 96))

    class Store:
        def __init__(self, reverse_targets: bool):
            self.reverse_targets = reverse_targets

        def build_window(self, *, start_bin, **_kwargs):
            target = [1000.0, 0.0] if self.reverse_targets else [0.0, 1000.0]
            return type(
                "Graph",
                (),
                {"start_bin": start_bin, "target": torch.tensor(target)},
            )()

    class Model:
        def __call__(self, graph):
            return type(
                "Output",
                (),
                {"prediction": torch.tensor([float(graph.start_bin), 5.0])},
            )()

    indices = torch.tensor([2, 7], dtype=torch.int32).numpy()
    expected = (7, 0)
    assert select_case(Store(False), Model(), indices, {}, 2) == expected
    assert select_case(Store(True), Model(), indices, {}, 2) == expected


def test_posterior_predictive_total_variance_identity_and_state_restoration():
    model = _model(num_concepts=3)
    graph = _toy_graph()
    model.eval()
    components = model.posterior_predictive_components(graph, sample_count=5)
    assert torch.allclose(
        components["posterior_predictive_variance"],
        components["expected_conditional_variance"]
        + components["joint_conditional_mean_variance"],
    )
    assert torch.equal(
        components["latent_only_conditional_mean_variance"],
        components["concept_parent_epistemic"],
    )
    assert not model.training
    assert not model.force_posterior_sampling
    assert not model.sample_parents


def test_case_posterior_predictive_summary_uses_joint_draws_and_is_seeded():
    model = _model(distribution="negative_binomial", num_concepts=2)
    graph = _toy_graph()
    model.eval()
    first = posterior_predictive_mc_components(
        model,
        graph,
        target_node=0,
        sample_count=8,
        seed=17,
    )
    replay = posterior_predictive_mc_components(
        model,
        graph,
        target_node=0,
        sample_count=8,
        seed=17,
    )
    assert first == replay
    assert first["posterior_predictive_interval_method"] == (
        "empirical_joint_posterior_predictive_draw_quantile"
    )
    assert (
        first["posterior_predictive_interval_low_95"]
        <= first["posterior_predictive_interval_high_95"]
    )
    assert first["posterior_predictive_mc_variance"] == pytest.approx(
        first["posterior_predictive_mc_expected_conditional_variance"]
        + first["posterior_predictive_mc_joint_conditional_mean_variance"]
    )
    assert 0.0 <= first["posterior_predictive_zero_probability"] <= 1.0

    with pytest.raises(RuntimeError, match="sentinel"):
        with model.latent_sampling(True, sample_parents=True):
            raise RuntimeError("sentinel")
    assert not model.force_posterior_sampling
    assert not model.sample_parents


def test_posterior_predictive_log_prob_uses_log_mean_exp_and_restores_state():
    model = _model(num_concepts=3)
    graph = _toy_graph()
    model.train()
    sample_count = 6

    torch.manual_seed(71)
    actual = model.posterior_predictive_log_prob(graph, sample_count=sample_count)
    assert model.training

    model.eval()
    torch.manual_seed(71)
    conditional = []
    with model.latent_sampling(True, sample_parents=True):
        with model.parameter_sampling(True):
            for _ in range(sample_count):
                output = model(graph)
                conditional.append(output.distribution.log_prob(graph.target))
    conditional = torch.stack(conditional)
    expected = torch.logsumexp(conditional, dim=0) - torch.log(
        conditional.new_tensor(sample_count)
    )
    assert torch.allclose(actual, expected)
    assert not torch.allclose(actual, conditional.mean(dim=0))


def test_unbiased_empirical_crps_matches_explicit_u_statistic():
    samples = torch.tensor([[[-2.0, 1.0]], [[0.0, 4.0]], [[3.0, 2.0]], [[5.0, -1.0]]])
    target = torch.tensor([[1.5, 0.5]])

    pairwise = (samples[:, None] - samples[None, :]).abs()
    expected = (samples - target).abs().mean(dim=0) - (
        pairwise.sum(dim=(0, 1)) / (2 * samples.size(0) * (samples.size(0) - 1))
    )

    assert torch.allclose(_unbiased_empirical_crps(samples, target), expected)


def test_joint_posterior_predictive_metrics_share_draws_and_isolate_rng():
    model = _model(num_concepts=3)
    graph = _toy_graph()
    model.train()
    sample_count = 7
    seed = 83
    rng_before = torch.random.get_rng_state().clone()

    actual = model.posterior_predictive_metrics(
        graph,
        sample_count=sample_count,
        seed=seed,
    )

    assert model.training
    assert not model.force_posterior_sampling
    assert not model.sample_parents
    assert torch.equal(torch.random.get_rng_state(), rng_before)

    model.eval()
    torch.manual_seed(seed)
    conditional_log_prob = []
    predictive_samples = []
    with model.latent_sampling(True, sample_parents=True):
        with model.parameter_sampling(True):
            for _ in range(sample_count):
                output = model(graph)
                conditional_log_prob.append(output.distribution.log_prob(graph.target))
                predictive_samples.append(output.distribution.sample())
    stacked_log_prob = torch.stack(conditional_log_prob)
    expected_nll = -torch.logsumexp(stacked_log_prob, dim=0) + torch.log(
        stacked_log_prob.new_tensor(sample_count)
    )
    expected_crps = _unbiased_empirical_crps(
        torch.stack(predictive_samples),
        graph.target,
    )

    assert torch.allclose(actual["posterior_predictive_nll"], expected_nll)
    assert torch.allclose(actual["posterior_predictive_crps"], expected_crps)


def test_joint_posterior_predictive_metrics_restore_state_after_exception(
    monkeypatch,
):
    model = _model(num_concepts=2)
    graph = _toy_graph()
    model.train()
    rng_before = torch.random.get_rng_state().clone()
    original_forward = model.forward
    calls = 0

    def failing_forward(value):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("posterior-predictive sentinel")
        return original_forward(value)

    monkeypatch.setattr(model, "forward", failing_forward)
    with pytest.raises(RuntimeError, match="posterior-predictive sentinel"):
        model.posterior_predictive_metrics(graph, sample_count=3, seed=5)

    assert model.training
    assert torch.equal(torch.random.get_rng_state(), rng_before)
    assert not model.force_posterior_sampling
    assert not model.sample_parents
    assert all(
        not module.force_posterior_sampling
        for module in model.modules()
        if isinstance(module, BayesParam)
    )


def test_bn_checkpoint_semantics_version_prevents_silent_legacy_loading():
    source = _model(num_concepts=2)
    target = _model(num_concepts=2)
    state = source.state_dict()
    target.load_state_dict(state)
    source.eval()
    target.eval()
    assert torch.equal(source(_toy_graph()).prediction, target(_toy_graph()).prediction)

    legacy_state = dict(state)
    legacy_state.pop("_bn_semantics_version")
    with pytest.raises(RuntimeError, match="predates"):
        target.load_state_dict(legacy_state)
