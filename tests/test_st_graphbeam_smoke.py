from pathlib import Path
import sys

import pytest
import torch

from routenam.data import build_grid_spatiotemporal_graph, concat_spatiotemporal_graph_batches
from routenam.graph_data import SpatioTemporalGraphBatch
from routenam.models import STGraphBEAM, STGraphBEAMBN


def make_graph(*, batch_size: int = 1, temporal_lags: int = 1) -> SpatioTemporalGraphBatch:
    demand = torch.rand(batch_size, 4, 2, 2)
    supply = torch.rand(batch_size, 4, 2, 2)
    additional = torch.rand(batch_size, 2)
    target = torch.randint(0, 4, (batch_size, 1, 2, 2), dtype=torch.float32)
    return build_grid_spatiotemporal_graph(
        demand,
        supply,
        additional,
        target,
        temporal_lags=temporal_lags,
        include_temporal_reverse_edges=temporal_lags > 1,
        target_lag_feature_count=4,
    )


@pytest.mark.parametrize(
    ("distribution", "parameter_count"),
    (("negative_binomial", 2), ("student_t", 3), ("zinb", 3)),
)
def test_st_graphbeam_forward_is_probabilistic_and_interpretable(distribution, parameter_count):
    torch.manual_seed(0)
    graph = make_graph()
    model = STGraphBEAM(
        in_features=graph.node_features.size(1),
        num_concepts=4,
        hidden_channels=8,
        distribution=distribution,
    )

    output = model(graph)

    assert output.prediction.shape == (4,)
    assert output.concept_z.shape == (4, 4)
    assert output.concept_contributions.shape == (4, 4, parameter_count)
    assert output.evidence_alpha.shape[1] == 4
    assert output.evidence_edge_index.shape[0] == 2
    assert torch.isfinite(output.prediction).all()
    assert torch.isfinite(model.nll(graph))


def test_graph_batches_are_model_neutral_and_concatenate_disjoint_windows():
    first = make_graph(temporal_lags=2)
    second = make_graph(temporal_lags=2)

    combined = concat_spatiotemporal_graph_batches([first, second])

    assert isinstance(combined, SpatioTemporalGraphBatch)
    assert combined.node_features.size(0) == first.node_features.size(0) + second.node_features.size(0)
    assert combined.target_node_index.numel() == 8
    assert combined.num_edge_types == first.num_edge_types
    assert combined.target_lag_features is not None
    assert combined.target_lag_features.shape == (8, 4)
    assert int(combined.edge_index.max()) < combined.node_features.size(0)


def test_base_and_bn_variants_support_explicit_persistence():
    graph = make_graph(temporal_lags=2)
    common = {
        "in_features": graph.node_features.size(1),
        "num_concepts": 3,
        "hidden_channels": 8,
        "num_edge_types": graph.num_edge_types,
        "lag_residual_features": 4,
        "lag_residual_hidden_channels": 8,
        "persistence_residual": True,
    }

    base_output = STGraphBEAM(**common)(graph)
    bn_model = STGraphBEAMBN(**common).eval()
    bn_output = bn_model(graph)

    assert base_output.persistence_residual is not None
    assert base_output.persistence_residual.shape == (4,)
    assert bn_output.persistence_residual is not None
    assert bn_output.persistence_link_contribution is not None
    expected_link = torch.sigmoid(bn_model.persistence_logit) * graph.persistence_lag.clamp_min(0.0)
    assert torch.allclose(bn_output.persistence_link_contribution, expected_link)
    assert torch.isfinite(bn_model.nll(graph))


def test_hybrid_training_loss_combines_distribution_and_point_terms():
    scripts_path = Path(__file__).resolve().parents[1] / "scripts"
    if str(scripts_path) not in sys.path:
        sys.path.insert(0, str(scripts_path))
    from train_st_graphbeam import compute_training_loss

    graph = make_graph()
    model = STGraphBEAM(
        in_features=graph.node_features.size(1),
        num_concepts=3,
        hidden_channels=8,
    ).eval()

    loss, components = compute_training_loss(
        model,
        graph,
        loss_name="hybrid_mse",
        hybrid_loss_weight=0.1,
    )

    assert torch.allclose(loss.detach(), components["nll"] + 0.1 * components["mse"])
    assert components["log1p_mse"].item() >= 0
