# RouteNAM

RouteNAM is a probabilistic forecaster for dynamic graphs whose explanation is part of its computation.
It forecasts the next value at every node (for example, next-hour pickups per city zone) as a full
forecast distribution. Each forecast is built from a few learned scalar *concepts*. Every concept

1. chooses, with explicit probabilities, among encoded past states of the graph (the *source choice*),
2. condenses this choice into one uncertain number (a Gaussian mixture whose weights are the source
   probabilities), and
3. passes this number through one shape function per distribution parameter (for example mean, size,
   and zero-inflation probability of a count distribution).

The effects are added on the link scale. The *local report* of each forecast lists the source probabilities,
the zero-anchored effects per parameter, the lag correction and persistence term, and the aleatoric and
epistemic uncertainty; in the posterior-mean forward pass, its link-scale terms add up exactly to the
model's link-scale predictors.

This repository contains the model, the training pipeline, the local-report generator, the public-data
pipelines, the synthetic ground-truth benchmark, and the exact configurations of the paper's main fits.

> Paper: *RouteNAM: Source-Attributed Additive Probabilistic Forecasting on Dynamic Graphs.*
> Julian Teusch, Sören Schleibaum, Monika Sester, Sven Hartmann. KDD 2027.

## What is included, and what is not

| Included | Not included |
|---|---|
| RouteNAM model and its deterministic-attention variant (RouteNAM-Base) | Baseline models of the paper |
| Training and evaluation scripts (posterior-predictive NLL/CRPS, point metrics) | Private datasets (Berlin and Hamburg e-scooter data) |
| Local-report generator (figure panels and summary CSV) | Raw or processed data of any dataset |
| Download and graph-building pipelines for the nine public datasets | Trained checkpoints |
| Synthetic ground-truth benchmark (generator, training, recovery metrics) | |
| Configurations of the paper's Full fits (nine public datasets, synthetic benchmark) | |

## Installation

Python 3.10 or newer. A CUDA GPU is recommended for the paper configurations; every script also runs on CPU.

```bash
pip install -e ".[data,dev]"   # "data" is needed only for downloading and building datasets
pytest                         # about 10 s on CPU, includes an end-to-end smoke test
```

The smoke test builds a small synthetic OD graph, trains RouteNAM for two epochs, and writes a local report.

## Data

All data are downloaded from the original providers; their terms of use apply. Nothing is redistributed
with this repository. By default, raw files go to `data/.../raw` and graph artifacts to
`data/public_mobility/temporal_od_graphs` and `data/contextual_sensor_networks/sensor_graphs`.

| Dataset (paper) | Source key | City | Config |
|---|---|---|---|
| Washington DC Bikeshare | `capital_bikeshare` | `WashingtonDC` | `configs/washingtondc_capital_bikeshare.sh` |
| Chicago Divvy | `divvy` | `Chicago` | `configs/chicago_divvy.sh` |
| Jersey City Citi Bike | `citibike_jc` | `JerseyCity` | `configs/jerseycity_citibike.sh` |
| NYC Citi Bike | `citibike` | `NewYork` | `configs/nyc_citibike.sh` |
| NYC Yellow Taxi | `nyc_tlc_yellow` | `NewYork` | `configs/nyc_yellow_taxi.sh` |
| NYC HVFHV (ride-hailing) | `nyc_tlc_fhvhv` | `NewYork` | `configs/nyc_hvfhv.sh` |
| Beijing Air Quality | `beijing_air_quality` | – | `configs/beijing_air_quality.sh` |
| UCI Electricity | `uci_electricity` | – | `configs/uci_electricity.sh` |
| OPSD Renewables | `opsd_renewables` | – | `configs/opsd_renewables.sh` |

**Mobility OD datasets** (January–March 2024, hourly time steps, 1-km cells or taxi zones). Three steps produce
the training input `*_odgraph_context_spatial.npz`:

```bash
# 1. Download trips, build the OD graph, add calendar, node-context, and Meteostat weather features
python scripts/build_public_mobility_graph_suite.py --sources citibike_jc \
  --months 2024-01 2024-02 2024-03 --profile practical --download --augment_context --include_weather

# 2. Download the public-transport GTFS feeds of the city
python scripts/fetch_gtfs_feeds.py --cities JerseyCity

# 3. Add OpenStreetMap and GTFS spatial context
python scripts/build_spatial_context_suite.py --network_type all_public \
  --paths data/public_mobility/temporal_od_graphs/JerseyCity_citibike_jc_202401_202403_gcs_1000_tbs_1_odgraph_context.npz
```

The WMATA feeds for Washington DC require a free API key in the environment variable `WMATA_API_KEY`
(or in a `.env` file in the repository root). OpenStreetMap is queried live through the Overpass API;
if the server rejects a request, step 3 stops with an error, and rerunning it usually succeeds.

**Sensor and energy datasets:**

```bash
python scripts/fetch_contextual_sensor_network_data.py --sources beijing_air_quality uci_electricity opsd_renewables
python scripts/prepare_contextual_sensor_network_graphs.py --sources beijing_air_quality uci_electricity opsd_renewables
```

## Training

Each config runs the exact training arguments of the paper's Full fits, recovered from the stored run
arguments of the original checkpoints (identical for seeds 42, 43, and 44):

```bash
bash configs/washingtondc_capital_bikeshare.sh 42          # seed 42; the paper uses 42, 43, 44
bash configs/beijing_air_quality.sh 43 --device cpu        # further arguments override stored values
```

Environment variables: `DATA_ROOT` (default `data`), `OUT_DIR` (default `results`), `DEVICE`
(default `cuda`). Each run writes `result.csv` and `checkpoint.pt` to `$OUT_DIR/<dataset>/seed_<seed>/`.
Main fields of `result.csv`:

| Field | Meaning |
|---|---|
| `nll`, `crps` | Posterior-predictive scores: Monte Carlo over 64 joint draws of latent routes, concepts, and weights, on 128 evenly spaced test windows |
| `conditional_nll`, `conditional_crps` | Posterior-mean scores: conditional distribution of the posterior-mean forward pass (posterior-mean weights, concept means) |
| `mae`, `r2` | Point accuracy of the posterior-mean forward pass |

## Local report of a forecast

```bash
python scripts/generate_od_graphbeam_case_study.py --checkpoint results/jerseycity_citibike/seed_42/checkpoint.pt
```

The script selects a test case (or uses `--start_bin` and `--target_node`) and writes the local report
to `results/local_report/`: figure panels for the source probabilities, shape functions, and the exact
link-scale decomposition, and a summary CSV with the predictive interval, aleatoric and epistemic
uncertainty, lag correction, and persistence term.

## Synthetic ground-truth benchmark

```bash
bash configs/synthetic_benchmark.sh 42
```

The config first generates the benchmark (negative binomial counts on an 8×8 grid with planted sources,
concepts, and effects; generator seed 13) and then trains and scores RouteNAM, including recovery of
planted sources, concepts, and effects. The run checks the generated data against the benchmark of the
paper and stops if they differ.

## Reproducibility notes

- **Checkpoints.** With this code, the stored checkpoints of the paper's Full fits for Washington DC,
  NYC Yellow Taxi, and Beijing reproduce their stored test scores (conditional NLL, MAE, R²) up to the
  six stored decimals; Beijing matches bit for bit.
- **Data.** For Jersey City, the downloaded trip files and the rebuilt base and context graphs (including
  Meteostat weather) are identical to the paper's artifacts. The synthetic benchmark data are
  regenerated bit for bit. Beijing differs only in percentile features, by at most 6·10⁻⁶ relative.
- **Live sources.** OpenStreetMap and GTFS feeds change over time, so spatial context features built
  today differ from those of the paper (for Jersey City, by up to 7 % relative).
- **Retraining.** GPU training uses non-deterministic CUDA kernels; retrained models can therefore differ
  slightly from the paper's fits even with the same seed and data.
- **Preprocessing.** As for the paper's fits, static node-context statistics, normalization constants,
  the correlation edges of UCI Electricity and OPSD, and the bidirectional interpolation of missing
  Beijing values use the full period of each dataset.

## Code map

| Path | Content |
|---|---|
| `src/routenam/models/st_graphbeam_bn.py` | RouteNAM (`STGraphBEAMBN`, alias `routenam.models.RouteNAM`) |
| `src/routenam/models/st_graphbeam.py` | Graph encoder, variational layers, deterministic-attention variant (`STGraphBEAM`, alias `RouteNAMBase`) |
| `src/routenam/data/od_graph.py`, `sensor_graph.py` | Graph stores that build history windows from artifacts |
| `src/routenam/data/public_mobility.py`, `contextual_sensor_networks.py` | Download and graph building |
| `src/routenam/data/spatial_context.py`, `gtfs_feeds.py` | OpenStreetMap and GTFS context features |
| `src/routenam/synthetic/` | Synthetic benchmark generator |
| `src/routenam/scoring.py` | Point metrics and CRPS |
| `scripts/train_od_graphbeam.py`, `train_sensor_graphbeam.py` | Training and evaluation |
| `scripts/generate_od_graphbeam_case_study.py` | Local report |
| `scripts/evaluate_synthetic_st_explainability.py` | Synthetic benchmark |
| `configs/` | Paper configurations |

Internal names: *ST-GraphBEAM-BN* and model variant `bn` denote RouteNAM; model variant `graphbeam`
denotes RouteNAM-Base.

## Citation

```bibtex
@inproceedings{teusch2027routenam,
  title     = {{RouteNAM}: Source-Attributed Additive Probabilistic Forecasting on Dynamic Graphs},
  author    = {Teusch, Julian and Schleibaum, S{\"o}ren and Sester, Monika and Hartmann, Sven},
  booktitle = {Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD '27)},
  publisher = {ACM},
  year      = {2027},
  doi       = {}
}
```

## License

MIT License, see [LICENSE](LICENSE). The datasets are subject to the terms of their providers.
