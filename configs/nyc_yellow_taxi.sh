#!/usr/bin/env bash
# RouteNAM Full configuration: NYC Yellow Taxi.
# Exact training arguments of the paper's Full fits, recovered from the stored run
# arguments of the checkpoints for seeds 42, 43, 44 (identical across seeds).
# Usage: bash configs/nyc_yellow_taxi.sh [SEED] [EXTRA ARGS...]   (env: DATA_ROOT=data, OUT_DIR=results, DEVICE=cuda)
set -euo pipefail
SEED="${1:-42}"
shift || true  # remaining arguments are appended and override the stored values
DATA_ROOT="${DATA_ROOT:-data}"
RUN_DIR="${OUT_DIR:-results}/nyc_yellow_taxi/seed_${SEED}"
mkdir -p "${RUN_DIR}"
python scripts/train_od_graphbeam.py \
  --graph_path "${DATA_ROOT}/public_mobility/temporal_od_graphs/NewYork_nyc_tlc_yellow_202401_202403_gcs_1000_tbs_1_odgraph_context_spatial.npz" \
  --grid_cell_size 1000 \
  --time_bin_size 6.0 \
  --timesteps 4 \
  --predict_ahead 0 \
  --include_od_edges \
  --temporal_lags 3 \
  --include_temporal_reverse_edges \
  --edge_weight_transform linear \
  --node_count_transform log1p \
  --include_od_node_features \
  --od_node_feature_transform log1p \
  --include_node_context_features \
  --node_context_feature_transform log1p \
  --no-include_graph_level_features \
  --graph_level_feature_transform log1p \
  --target_lag_feature_count 4 \
  --epochs 500 \
  --patience 100 \
  --learning_rate 0.0021560970118074 \
  --min_learning_rate 1.7547163747130633e-06 \
  --weight_decay 1.367707034373112e-06 \
  --adam_beta2 0.99 \
  --adam_eps 1e-10 \
  --hidden_channels 96 \
  --gnn_layers 3 \
  --num_concepts 12 \
  --model_variant bn \
  --effect_hidden_channels 32 \
  --effect_layers 2 \
  --lag_residual_features 4 \
  --lag_residual_hidden_channels 32 \
  --persistence_residual \
  --aggregation_mode dual \
  --evidence_pooling softmax \
  --distribution zinb \
  --kl_weight 7.189643628072538e-07 \
  --prior_std 0.7978897599005548 \
  --latent_kl_weight 0.0002907804281428 \
  --concept_kl_weight 0.0001463675103091 \
  --edge_kl_weight 0.0005024748959921 \
  --concept_prior_std 1.379371759553595 \
  --edge_prior uniform \
  --parent_temperature 0.7015332437679808 \
  --no-sample_parents \
  --concept_free_bits 0.0 \
  --edge_free_bits 0.0 \
  --bn_curriculum teacher_free \
  --bn_deterministic_epochs 8 \
  --bn_anneal_epochs 24 \
  --bn_kl_start_fraction 0.0 \
  --bn_parameter_kl_start_fraction 0.0 \
  --nb_total_count_bias_init -1.0 \
  --zinb_zero_logit_bias_init -4.0 \
  --dropout 0.02 \
  --loss hybrid_log1p_mse \
  --hybrid_loss_weight 0.0236709573054772 \
  --training_protocol single \
  --mean_stage_epochs 8 \
  --mean_stage_loss log1p_mse \
  --calibration_stage_epochs 4 \
  --grad_clip 1.0 \
  --gradient_accumulation_steps 1 \
  --window_batch_size 8 \
  --eval_window_batch_size 8 \
  --window_cache_size 512 \
  --lr_scheduler cosine \
  --warmup_epochs 2 \
  --plateau_factor 0.5 \
  --plateau_patience 5 \
  --early_stop_metric nll \
  --eval_split test \
  --train_fraction 0.7 \
  --valid_fraction 0.15 \
  --split_gap_windows 0 \
  --max_train_windows_per_epoch 960 \
  --max_eval_windows 128 \
  --crps_samples 160 \
  --posterior_predictive_samples 64 \
  --mc_uncertainty_samples 0 \
  --eval_every 1 \
  --log_every 100 \
  --seed "${SEED}" \
  --device "${DEVICE:-cuda}" \
  --results_csv "${RUN_DIR}/result.csv" \
  --checkpoint_path "${RUN_DIR}/checkpoint.pt" \
  "$@"
