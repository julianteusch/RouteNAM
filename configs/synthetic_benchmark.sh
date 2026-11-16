#!/usr/bin/env bash
# RouteNAM Full configuration: synthetic ground-truth benchmark (8x8 grid, generator seed 13).
# Exact arguments of the paper's synthetic Full fits, recovered from the stored run arguments of the
# checkpoints for seeds 42, 43, 44 (identical across seeds). Step 1 generates the frozen dataset if it is missing.
# Usage: bash configs/synthetic_benchmark.sh [SEED] [EXTRA ARGS...]   (env: DATA_ROOT=data, OUT_DIR=results, DEVICE=cuda)
set -euo pipefail
SEED="${1:-42}"
shift || true  # remaining arguments are appended and override the stored values
DATA_ROOT="${DATA_ROOT:-data}"
RUN_DIR="${OUT_DIR:-results}/synthetic_benchmark/seed_${SEED}"
mkdir -p "${RUN_DIR}"
if [ ! -f "${DATA_ROOT}/synthetic_explainability/SyntheticSTExplainEasy_gcs_1000_tbs_1_d1_2048_d2_8_d3_8_addf_6.npy" ]; then
  python scripts/generate_synthetic_st_explainability.py --output_dir "${DATA_ROOT}/synthetic_explainability" \
    --city SyntheticSTExplainEasy --steps 2048 --rows 8 --cols 8 --grid_cell_size 1000 --time_bin_size 1.0 \
    --seed 13 --difficulty easy
fi
python scripts/evaluate_synthetic_st_explainability.py \
  --data_dir "${DATA_ROOT}/synthetic_explainability" \
  --no-generate_dataset \
  --city SyntheticSTExplainEasy \
  --synthetic_steps 2048 \
  --synthetic_rows 8 \
  --synthetic_cols 8 \
  --synthetic_seed 13 \
  --synthetic_difficulty easy \
  --grid_cell_size 1000 \
  --time_bin_size 1.0 \
  --timesteps 4 \
  --model_variant bn \
  --predict_ahead -1 \
  --epochs 600 \
  --patience 140 \
  --batch_size 16 \
  --learning_rate 0.0007 \
  --weight_decay 3e-05 \
  --hidden_channels 128 \
  --gnn_layers 3 \
  --num_concepts 8 \
  --effect_hidden_channels 64 \
  --effect_layers 2 \
  --temporal_lags 1 \
  --no-include_temporal_reverse_edges \
  --lag_residual_features 0 \
  --lag_residual_hidden_channels 8 \
  --no-persistence_residual \
  --distribution negative_binomial \
  --kl_weight 1e-06 \
  --prior_std 1.0 \
  --latent_kl_weight 1e-05 \
  --concept_kl_weight 1e-05 \
  --edge_kl_weight 1e-06 \
  --concept_prior_std 1.5 \
  --edge_prior edge_weight \
  --parent_temperature 0.2 \
  --no-sample_parents \
  --concept_free_bits 0.0 \
  --edge_free_bits 0.0 \
  --bn_curriculum teacher_free \
  --bn_deterministic_epochs 12 \
  --bn_anneal_epochs 36 \
  --bn_kl_start_fraction 0.0 \
  --bn_parameter_kl_start_fraction 0.01 \
  --dropout 0.02 \
  --loss nll \
  --hybrid_loss_weight 0.0 \
  --early_stop_metric nll \
  --crps_samples 64 \
  --posterior_predictive_samples 64 \
  --ood_event_intensity 1.5 \
  --epistemic_method mc_posterior \
  --epistemic_samples 16 \
  --evidence_active_threshold 0.1 \
  --run_label bn_replacement_bn_sampled_k8_nll \
  --max_plot_points 6000 \
  --seeds "${SEED}" \
  --device "${DEVICE:-cuda}" \
  --checkpoint_path "${RUN_DIR}/checkpoint.pt" \
  --results_csv "${RUN_DIR}/result.csv" \
  --table_tex "${RUN_DIR}/table.tex" \
  --figure_dir "${RUN_DIR}/figures" \
  "$@"
