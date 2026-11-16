#!/usr/bin/env bash
# RouteNAM Full configuration: Beijing Air Quality.
# Exact training arguments of the paper's Full fits, recovered from the stored run
# arguments of the checkpoints for seeds 42, 43, 44 (identical across seeds).
# Usage: bash configs/beijing_air_quality.sh [SEED] [EXTRA ARGS...]   (env: DATA_ROOT=data, OUT_DIR=results, DEVICE=cuda)
set -euo pipefail
SEED="${1:-42}"
shift || true  # remaining arguments are appended and override the stored values
DATA_ROOT="${DATA_ROOT:-data}"
RUN_DIR="${OUT_DIR:-results}/beijing_air_quality/seed_${SEED}"
mkdir -p "${RUN_DIR}"
python scripts/train_sensor_graphbeam.py \
  --graph_path "${DATA_ROOT}/contextual_sensor_networks/sensor_graphs/beijing_air_quality_practical_sensor_graph.npz" \
  --timesteps 12 \
  --predict_ahead 0 \
  --temporal_lags 3 \
  --no-include_temporal_reverse_edges \
  --value_feature_transform zscore \
  --include_node_context_features \
  --include_graph_level_features \
  --target_lag_feature_count 4 \
  --epochs 500 \
  --patience 100 \
  --learning_rate 0.002639482711882568 \
  --weight_decay 1.5718171706541338e-07 \
  --hidden_channels 64 \
  --gnn_layers 2 \
  --num_concepts 16 \
  --model_variant bn \
  --effect_hidden_channels 16 \
  --effect_layers 2 \
  --lag_residual_features 4 \
  --lag_residual_hidden_channels 16 \
  --persistence_residual \
  --aggregation_mode dual \
  --evidence_pooling softmax \
  --distribution student_t \
  --kl_weight 1.8928037703226417e-06 \
  --prior_std 0.8413961519780305 \
  --latent_kl_weight 0.0009235676326800868 \
  --concept_kl_weight 6.268937562497151e-05 \
  --edge_kl_weight 0.00043785745184972283 \
  --concept_prior_std 0.5019177132975937 \
  --edge_prior uniform \
  --parent_temperature 0.917420071553317 \
  --no-sample_parents \
  --dropout 0.0 \
  --grad_clip 1.0 \
  --adam_beta2 0.999 \
  --adam_eps 1e-10 \
  --loss hybrid_mse \
  --hybrid_loss_weight 1.343132833616981e-08 \
  --training_protocol single \
  --mean_stage_epochs 8 \
  --mean_stage_loss mse \
  --calibration_stage_epochs 8 \
  --lr_scheduler plateau \
  --min_learning_rate 0.0 \
  --warmup_epochs 0 \
  --plateau_factor 0.5 \
  --plateau_patience 4 \
  --train_fraction 0.7 \
  --valid_fraction 0.15 \
  --max_train_windows_per_epoch 384 \
  --max_eval_windows 128 \
  --crps_samples 64 \
  --posterior_predictive_samples 64 \
  --mc_uncertainty_samples 0 \
  --eval_every 1 \
  --early_stop_metric nll \
  --seed "${SEED}" \
  --device "${DEVICE:-cuda}" \
  --results_csv "${RUN_DIR}/result.csv" \
  --checkpoint_path "${RUN_DIR}/checkpoint.pt" \
  "$@"
