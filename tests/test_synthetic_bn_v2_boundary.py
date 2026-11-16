from __future__ import annotations

import argparse
from types import MethodType, SimpleNamespace

import pytest
import torch

from routenam.models.st_graphbeam_bn import STGraphBEAMBN
from scripts import evaluate_synthetic_st_explainability as runner


def _args(tmp_path, *, seed: int = 42) -> argparse.Namespace:
    return argparse.Namespace(
        model_variant="bn",
        seeds=[seed],
        generate_dataset=False,
        overwrite_dataset=False,
        synthetic_seed=13,
        early_stop_metric="nll",
        crps_samples=64,
        posterior_predictive_samples=64,
        checkpoint_dir=tmp_path / f"checkpoints_seed{seed}",
        checkpoint_path=None,
        results_csv=tmp_path / f"results_seed{seed}.csv",
        table_tex=tmp_path / f"table_seed{seed}.tex",
        figure_dir=tmp_path / f"figures_seed{seed}",
        data_dir=tmp_path,
        truth_path=None,
        run_label="final",
        sample_parents=False,
        parent_temperature=0.2,
    )


def _tiny_bn_model() -> STGraphBEAMBN:
    return STGraphBEAMBN(
        in_features=1,
        num_concepts=2,
        hidden_channels=4,
        gnn_layers=1,
        num_edge_types=1,
        distribution="normal",
    )


def test_bn_v2_launch_boundary_requires_single_read_only_seed(tmp_path):
    args = _args(tmp_path)
    runner.validate_run_boundary(args)

    for mutation, message in (
        ({"seeds": [42, 43]}, "exactly one seed"),
        ({"generate_dataset": True}, "--no-generate_dataset"),
        ({"overwrite_dataset": True}, "never overwrite"),
        ({"synthetic_seed": 14}, "synthetic_seed=13"),
        ({"early_stop_metric": "mse"}, "early_stop_metric=nll"),
        ({"posterior_predictive_samples": 1}, "at least two"),
    ):
        invalid = argparse.Namespace(**vars(args))
        for key, value in mutation.items():
            setattr(invalid, key, value)
        with pytest.raises(ValueError, match=message):
            runner.validate_run_boundary(invalid)


def test_bn_v2_read_only_path_never_calls_generator(tmp_path, monkeypatch):
    args = _args(tmp_path)

    def fail_writer(*_args, **_kwargs):
        raise AssertionError("dataset writer must not be called")

    monkeypatch.setattr(runner, "write_synthetic_st_explainability", fail_writer)
    runner.ensure_synthetic_dataset(args)


def test_frozen_repository_artifacts_match_launch_hashes():
    data_path = (
        runner.PROJECT_ROOT / "data/synthetic_explainability/"
        "SyntheticSTExplainEasy_gcs_1000_tbs_1_d1_2048_d2_8_d3_8_addf_6.npy"
    )
    truth_path = data_path.with_name(f"{data_path.stem}_truth.npz")
    if not data_path.exists() or not truth_path.exists():
        pytest.skip("Frozen synthetic artifacts are external to the Git branch.")
    artifacts = runner.SyntheticArtifactPaths(
        data_path=data_path.resolve(),
        truth_path=truth_path.resolve(),
        data_sha256=runner.sha256_file(data_path),
        truth_sha256=runner.sha256_file(truth_path),
    )

    runner.validate_frozen_bn_v2_artifacts(artifacts)
    assert artifacts.data_sha256 == runner.FROZEN_SYNTHETIC_DATA_SHA256


def test_single_seed_processes_resolve_disjoint_outputs(tmp_path):
    paths = []
    for seed in (42, 43, 44):
        args = _args(tmp_path, seed=seed)
        runner.validate_run_boundary(args)
        checkpoint = runner.checkpoint_output_path(args, seed=seed)
        paths.append(
            (
                args.results_csv.resolve(),
                checkpoint,
                args.table_tex.resolve(),
                args.figure_dir.resolve(),
            )
        )
    assert all(len({row[index] for row in paths}) == 3 for index in range(4))


def test_bn_v2_checkpoint_is_strict_hashed_and_uses_state_dict(tmp_path):
    data_path = tmp_path / "data.npy"
    truth_path = tmp_path / "truth.npz"
    data_path.write_bytes(b"frozen data")
    truth_path.write_bytes(b"frozen truth")
    artifacts = runner.SyntheticArtifactPaths(
        data_path=data_path,
        truth_path=truth_path,
        data_sha256=runner.sha256_file(data_path),
        truth_sha256=runner.sha256_file(truth_path),
    )
    args = _args(tmp_path)
    row = {
        "best_epoch": 3.0,
        "best_valid_metric": 1.1,
        "nll": 1.25,
        "posterior_predictive_nll": 1.25,
        "conditional_nll": 1.5,
        "crps": 0.35,
        "posterior_predictive_crps": 0.35,
        "conditional_crps": 0.4,
    }
    previous_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        result = runner.save_checkpoint(
            model=_tiny_bn_model(),
            args=args,
            seed=42,
            row=row,
            artifacts=artifacts,
        )
    finally:
        torch.set_float32_matmul_precision(previous_precision)

    checkpoint_path = runner.checkpoint_output_path(args, seed=42)
    assert checkpoint_path is not None
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    runner.validate_bn_v2_checkpoint(checkpoint)
    assert "state_dict" in checkpoint
    assert "model_state_dict" not in checkpoint
    assert checkpoint["data_path"] == str(data_path.resolve())
    assert checkpoint["truth_path"] == str(truth_path.resolve())
    assert checkpoint["config_sha256"] == runner.config_sha256(checkpoint["args"])
    assert result["checkpoint_sha256"] == runner.sha256_file(checkpoint_path)

    with pytest.raises(RuntimeError, match="state_dict key"):
        runner.validate_bn_v2_checkpoint({"model_state_dict": checkpoint["state_dict"]})
    legacy_path = tmp_path / "legacy_v1.pt"
    torch.save({"model_state_dict": checkpoint["state_dict"]}, legacy_path)
    with pytest.raises(RuntimeError, match="state_dict key"):
        runner.load_bn_v2_checkpoint(legacy_path)
    checkpoint["final_metrics"]["nll"] = checkpoint["final_metrics"]["conditional_nll"]
    with pytest.raises(RuntimeError, match="canonical nll is not posterior-predictive"):
        runner.validate_bn_v2_checkpoint(checkpoint)


def test_final_shared_mc_scores_are_canonical_and_rng_isolated(monkeypatch):
    model = _tiny_bn_model()
    target = torch.tensor([0.0, 1.0])
    graph = SimpleNamespace(target=target)
    calls: list[tuple[int, int | None]] = []

    def forward(_self, _graph):
        prediction = torch.tensor([0.25, 0.75])
        return SimpleNamespace(
            prediction=prediction,
            distribution=torch.distributions.Normal(
                prediction,
                torch.ones_like(prediction),
            ),
        )

    def posterior_metrics(_self, _graph, _target, *, sample_count, seed):
        calls.append((sample_count, seed))
        return {
            "posterior_predictive_nll": torch.full_like(target, 1.25),
            "posterior_predictive_crps": torch.full_like(target, 0.35),
        }

    monkeypatch.setattr(model, "forward", MethodType(forward, model))
    monkeypatch.setattr(
        model,
        "posterior_predictive_metrics",
        MethodType(posterior_metrics, model),
    )
    monkeypatch.setattr(
        runner,
        "batch_to_graph",
        lambda _batch, _device, **_kwargs: (graph, target),
    )
    monkeypatch.setattr(
        runner,
        "predictive_distribution_crps",
        lambda _distribution, value, *, sample_count: torch.rand_like(value),
    )

    torch.manual_seed(987)
    rng_before = torch.random.get_rng_state().clone()
    metrics = runner.evaluate_prediction_metrics(
        model,
        [object(), object()],
        torch.device("cpu"),
        {},
        gaussian_sigma=1.0,
        crps_samples=64,
        crps_seed=42,
        posterior_predictive_samples=64,
        posterior_predictive_seed=42,
    )
    rng_after = torch.random.get_rng_state()

    assert calls == [(64, 42), (64, 43)]
    assert metrics["nll"] == pytest.approx(metrics["posterior_predictive_nll"])
    assert metrics["crps"] == pytest.approx(metrics["posterior_predictive_crps"])
    assert metrics["conditional_nll"] != pytest.approx(metrics["nll"])
    assert torch.equal(rng_before, rng_after)


def test_validation_evaluation_does_not_draw_crps(monkeypatch):
    model = _tiny_bn_model()
    graphs = [
        SimpleNamespace(target=torch.zeros(1), negative_log_prob=torch.ones(1)),
        SimpleNamespace(
            target=torch.zeros(3), negative_log_prob=torch.full((3,), 3.0)
        ),
    ]

    def forward(_self, graph):
        return SimpleNamespace(
            prediction=torch.zeros_like(graph.target),
            distribution=SimpleNamespace(
                log_prob=lambda _target: -graph.negative_log_prob
            ),
        )

    monkeypatch.setattr(model, "forward", MethodType(forward, model))
    monkeypatch.setattr(
        runner,
        "batch_to_graph",
        lambda graph, _device, **_kwargs: (graph, graph.target),
    )
    monkeypatch.setattr(
        runner,
        "predictive_distribution_crps",
        lambda *_args, **_kwargs: pytest.fail("validation must not draw CRPS"),
    )
    torch.manual_seed(123)
    rng_before = torch.random.get_rng_state().clone()
    metrics = runner.evaluate_prediction_metrics(
        model,
        graphs,
        torch.device("cpu"),
        {},
        gaussian_sigma=1.0,
    )
    assert metrics["predictive_nll"] == pytest.approx(2.0)
    assert "conditional_nll" not in metrics
    assert torch.equal(rng_before, torch.random.get_rng_state())


def test_legacy_graphbeam_checkpoint_keeps_original_payload(tmp_path):
    args = _args(tmp_path)
    args.model_variant = "graphbeam"
    args.posterior_predictive_samples = 0
    row = {"best_epoch": 2.0, "predictive_nll": 3.0}

    result = runner.save_checkpoint(
        model=torch.nn.Linear(1, 1),
        args=args,
        seed=42,
        row=row,
        artifacts=None,
    )
    checkpoint_path = runner.checkpoint_output_path(args, seed=42)
    assert checkpoint_path is not None
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    assert set(checkpoint) == {"model_state_dict", "row", "args"}
    assert "state_dict" not in checkpoint
    assert checkpoint["row"] == row
    assert "crps_samples" not in checkpoint["args"]
    assert "posterior_predictive_samples" not in checkpoint["args"]
    assert result == {"checkpoint_path": str(checkpoint_path)}


def test_legacy_graphbeam_metrics_keep_batch_mean_nll(monkeypatch):
    class LegacyModel(torch.nn.Module):
        def forward(self, graph):
            return SimpleNamespace(
                prediction=torch.zeros_like(graph.target),
                distribution=SimpleNamespace(
                    log_prob=lambda _target: -graph.negative_log_prob
                ),
            )

    batches = [
        SimpleNamespace(
            target=torch.zeros(1), negative_log_prob=torch.ones(1)
        ),
        SimpleNamespace(
            target=torch.zeros(3), negative_log_prob=torch.full((3,), 3.0)
        ),
    ]
    monkeypatch.setattr(
        runner,
        "batch_to_graph",
        lambda batch, _device, **_kwargs: (batch, batch.target),
    )

    metrics = runner.evaluate_prediction_metrics(
        LegacyModel(),
        batches,
        torch.device("cpu"),
        {},
        gaussian_sigma=1.0,
    )

    assert metrics["predictive_nll"] == pytest.approx(2.0)
    assert "conditional_nll" not in metrics
    assert "posterior_predictive_nll" not in metrics
    assert "predictive_crps" not in metrics


def test_bn_v2_table_uses_canonical_posterior_predictive_nll(tmp_path):
    row = {
        "model_variant": "bn",
        "r2": 0.1,
        "mae": 0.2,
        "nll": 1.234,
        "posterior_predictive_nll": 1.234,
        "predictive_nll": 9.876,
        "concept_abs_corr_mean": 0.3,
        "effect_abs_corr_mean": 0.4,
        "evidence_mass_mean": 0.5,
        "evidence_top1_mean": 0.6,
        "aleatoric_corr": 0.7,
        "coverage95_normal_approx": 0.8,
        "epistemic_ood_ratio": 0.9,
    }
    table_path = tmp_path / "synthetic.tex"

    runner.write_latex_table(table_path, [row])
    table = table_path.read_text()

    assert "Predictive NLL & 1.234" in table
    assert "Predictive NLL & 9.876" not in table
    graphbeam_row = {**row, "model_variant": "graphbeam"}
    del graphbeam_row["nll"]
    assert runner.format_predictive_nll([graphbeam_row]).startswith("9.876")
