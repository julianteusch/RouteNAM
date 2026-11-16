#!/usr/bin/env bash
# RouteNAM Full configuration: OPSD Renewables.
# Exact training arguments of the paper's Full fits, recovered from the stored run
# arguments of the checkpoints for seeds 42, 43, 44 (identical across seeds).
# Usage: bash configs/opsd_renewables.sh [SEED] [EXTRA ARGS...]   (env: DATA_ROOT=data, OUT_DIR=results, DEVICE=cuda)
set -euo pipefail
SEED="${1:-42}"
shift || true  # remaining arguments are appended and override the stored values
DATA_ROOT="${DATA_ROOT:-data}"
RUN_DIR="${OUT_DIR:-results}/opsd_renewables/seed_${SEED}"
mkdir -p "${RUN_DIR}"
python scripts/train_sensor_graphbeam.py \
  --graph_path "${DATA_ROOT}/contextual_sensor_networks/sensor_graphs/opsd_renewables_practical_sensor_graph.npz" \
  --timesteps 12 \
  --predict_ahead 0 \
  --temporal_lags 3 \
  --no-include_temporal_reverse_edges \
  --value_feature_transform zscore \
  --include_node_context_features \
  --include_graph_level_features \
  --target_lag_feature_count 2 \
  --epochs 500 \
  --patience 100 \
  --learning_rate 0.0008893724639836471 \
  --weight_decay 1.5841073842518301e-07 \
  --hidden_channels 32 \
  --gnn_layers 4 \
  --num_concepts 12 \
  --model_variant bn \
  --effect_hidden_channels 0 \
  --effect_layers 2 \
  --lag_residual_features 2 \
  --lag_residual_hidden_channels 64 \
  --no-persistence_residual \
  --aggregation_mode dual \
  --evidence_pooling softmax \
  --distribution student_t \
  --kl_weight 8.241925264876441e-07 \
  --prior_std 1.7717057775181906 \
  --latent_kl_weight 0.00015605705131325134 \
  --concept_kl_weight 0.0002547574607230156 \
  --edge_kl_weight 6.403036652671165e-06 \
  --concept_prior_std 1.6980611685434663 \
  --edge_prior edge_weight \
  --parent_temperature 0.45399253529817823 \
  --sample_parents \
  --dropout 0.1 \
  --grad_clip 0.5 \
  --adam_beta2 0.95 \
  --adam_eps 1e-08 \
  --loss nll \
  --hybrid_loss_weight 0.0 \
  --training_protocol single \
  --mean_stage_epochs 8 \
  --mean_stage_loss mse \
  --calibration_stage_epochs 8 \
  --lr_scheduler plateau \
  --min_learning_rate 0.0 \
  --warmup_epochs 0 \
  --plateau_factor 0.7 \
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
