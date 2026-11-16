from __future__ import annotations

import csv
import math
import re
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from routenam.data.sensor_graph import (
    SENSOR_GRAPH_LEVEL_FEATURE_NAMES,
    SENSOR_NODE_CONTEXT_FEATURE_NAMES,
    compute_sensor_graph_level_features,
    compute_sensor_node_context_features,
    sensor_additional_time_features,
)


@dataclass(frozen=True)
class ContextualSensorSource:
    name: str
    category: str
    city: str
    url: str
    filename: str
    source_url: str
    edge_mode: str
    default_top_k: int = 8
    default_max_nodes: int | None = None
    default_start: str | None = None
    default_end: str | None = None


@dataclass(frozen=True)
class ContextualSensorGraphSummary:
    source: str
    category: str
    city: str
    bins: int
    nodes: int
    directed_edges: int
    start_time: str
    end_time: str
    time_bin_size: float
    value_mean: float
    value_std: float
    missing_share: float
    node_temporal_features: int
    node_context_features: int
    graph_level_features: int
    output_path: str
    source_url: str

    def as_dict(self) -> dict[str, object]:
        return self.__dict__.copy()


@dataclass(frozen=True)
class LoadedContextFrame:
    frame: pd.DataFrame
    node_ids: list[str]
    node_lats: np.ndarray
    node_lons: np.ndarray
    time_bin_size: float
    value_name: str
    node_context_features: np.ndarray | None = None
    node_context_feature_names: tuple[str, ...] = ()
    graph_context_features: np.ndarray | None = None
    graph_context_feature_names: tuple[str, ...] = ()


CONTEXTUAL_SENSOR_CATEGORIES = (
    "electricity",
    "air_quality",
    "solar_wind",
    "epidemiology",
    "industrial_sensor_network",
)

CONTEXTUAL_EDGE_MODES = ("correlation", "geographic")

CONTEXTUAL_NODE_TEMPORAL_FEATURE_NAMES = (
    "ctx_value_z_roll_mean_short",
    "ctx_value_z_roll_std_short",
    "ctx_value_z_roll_mean_medium",
    "ctx_value_z_roll_std_medium",
    "ctx_value_z_roll_mean_long",
    "ctx_value_z_roll_std_long",
    "ctx_value_z_delta_1",
    "ctx_value_z_delta_short",
    "ctx_missing_flag",
    "ctx_missing_roll_medium",
)

CONTEXTUAL_GRAPH_FEATURE_NAMES = (
    "ctx_graph_value_z_roll_mean_short",
    "ctx_graph_value_z_roll_std_short",
    "ctx_graph_value_z_roll_mean_medium",
    "ctx_graph_value_z_roll_std_medium",
    "ctx_graph_value_z_roll_mean_long",
    "ctx_graph_value_z_roll_std_long",
    "ctx_graph_value_z_delta_1",
    "ctx_graph_missing_roll_medium",
    "ctx_time_bin_hours_log1p",
    "ctx_node_count_log1p",
    *(f"ctx_category_{category}" for category in CONTEXTUAL_SENSOR_CATEGORIES),
    *(f"ctx_edge_mode_{mode}" for mode in CONTEXTUAL_EDGE_MODES),
)

CONTEXTUAL_NODE_CONTEXT_FEATURE_NAMES = (
    "ctx_node_zero_share",
    "ctx_node_positive_share",
    "ctx_node_cv_abs",
    "ctx_node_mean_abs_delta",
    "ctx_node_p95_to_mean",
    "ctx_time_bin_hours_log1p",
    *(f"ctx_category_{category}" for category in CONTEXTUAL_SENSOR_CATEGORIES),
    *(f"ctx_edge_mode_{mode}" for mode in CONTEXTUAL_EDGE_MODES),
)


CONTEXTUAL_SENSOR_SOURCES: dict[str, ContextualSensorSource] = {
    "uci_electricity": ContextualSensorSource(
        name="uci_electricity",
        category="electricity",
        city="PortugalElectricityClients",
        url="https://archive.ics.uci.edu/static/public/321/electricityloaddiagrams20112014.zip",
        filename="electricityloaddiagrams20112014.zip",
        source_url="https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014",
        edge_mode="correlation",
        default_top_k=8,
        default_max_nodes=128,
        default_start="2014-01-01",
        default_end="2015-01-01",
    ),
    "beijing_air_quality": ContextualSensorSource(
        name="beijing_air_quality",
        category="air_quality",
        city="Beijing",
        url="https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip",
        filename="beijing_multi_site_air_quality.zip",
        source_url="https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data",
        edge_mode="geographic",
        default_top_k=5,
    ),
    "opsd_renewables": ContextualSensorSource(
        name="opsd_renewables",
        category="solar_wind",
        city="EuropePowerSystem",
        url="https://data.open-power-system-data.org/time_series/2020-10-06/time_series_60min_singleindex.csv",
        filename="opsd_time_series_60min_singleindex.csv",
        source_url="https://data.open-power-system-data.org/time_series/2020-10-06/",
        edge_mode="correlation",
        default_top_k=8,
        default_max_nodes=96,
        default_start="2018-01-01",
        default_end="2020-01-01",
    ),
    "jhu_covid_us_counties": ContextualSensorSource(
        name="jhu_covid_us_counties",
        category="epidemiology",
        city="USCounties",
        url=(
            "https://raw.githubusercontent.com/CSSEGISandData/COVID-19/master/"
            "csse_covid_19_data/csse_covid_19_time_series/time_series_covid19_confirmed_US.csv"
        ),
        filename="time_series_covid19_confirmed_US.csv",
        source_url="https://github.com/CSSEGISandData/COVID-19",
        edge_mode="geographic",
        default_top_k=8,
        default_max_nodes=256,
    ),
    "nasa_cmaps_fd001": ContextualSensorSource(
        name="nasa_cmaps_fd001",
        category="industrial_sensor_network",
        city="CMAPSSFD001",
        url="https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip",
        filename="nasa_cmaps_turbofan.zip",
        source_url="https://data.nasa.gov/dataset/Turbofan-engine-degradation-simulation-data-set/ff5v-kuh6",
        edge_mode="correlation",
        default_top_k=6,
    ),
}


BEIJING_STATION_COORDS = {
    "Aotizhongxin": (39.982, 116.397),
    "Changping": (40.218, 116.231),
    "Dingling": (40.292, 116.220),
    "Dongsi": (39.929, 116.417),
    "Guanyuan": (39.929, 116.339),
    "Gucheng": (39.914, 116.184),
    "Huairou": (40.328, 116.628),
    "Nongzhanguan": (39.937, 116.461),
    "Shunyi": (40.127, 116.655),
    "Tiantan": (39.886, 116.407),
    "Wanliu": (39.987, 116.287),
    "Wanshouxigong": (39.878, 116.352),
}


COUNTRY_COORDS = {
    "AT": (47.5, 14.5),
    "BE": (50.8, 4.5),
    "CH": (46.8, 8.2),
    "CZ": (49.8, 15.5),
    "DE": (51.2, 10.4),
    "DK": (56.0, 9.5),
    "ES": (40.2, -3.7),
    "FR": (46.2, 2.2),
    "GB": (54.0, -2.0),
    "IE": (53.4, -8.2),
    "IT": (42.8, 12.5),
    "NL": (52.1, 5.3),
    "NO": (60.5, 8.5),
    "PL": (52.0, 19.1),
    "PT": (39.6, -8.0),
    "SE": (62.0, 15.0),
}


def download_contextual_sensor_source(source: str, raw_dir: Path, *, force: bool = False) -> Path:
    spec = _source(source)
    path = raw_dir / source / spec.filename
    if path.exists() and not force:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    request = Request(spec.url, headers={"User-Agent": "nam-for-dm-contextual-sensors/0.1"})
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()
    with urlopen(request, timeout=600) as response, tmp_path.open("wb") as handle:
        shutil.copyfileobj(response, handle)
    tmp_path.replace(path)
    print(f"downloaded: {path}", flush=True)
    return path


def expected_contextual_sensor_path(source: str, raw_dir: Path) -> Path:
    spec = _source(source)
    return raw_dir / source / spec.filename


def build_contextual_sensor_graph(
    *,
    source: str,
    raw_path: Path,
    output_path: Path,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
    max_nodes: int | None = None,
    top_k: int | None = None,
    force: bool = False,
) -> ContextualSensorGraphSummary:
    spec = _source(source)
    start = start or (pd.Timestamp(spec.default_start) if spec.default_start else None)
    end = end or (pd.Timestamp(spec.default_end) if spec.default_end else None)
    max_nodes = max_nodes if max_nodes is not None else spec.default_max_nodes
    loaded = _load_context_frame(spec, raw_path, start=start, end=end, max_nodes=max_nodes)
    frame = loaded.frame.sort_index()
    if frame.empty:
        raise ValueError(f"No rows left for {source}")
    raw_values = frame.to_numpy(dtype=np.float32, copy=True)
    observed_mask = np.isfinite(raw_values)
    values = _fill_missing(raw_values)
    edge_src, edge_dst, edge_distance_m, edge_weight = _build_edges(
        values,
        loaded.node_lats,
        loaded.node_lons,
        mode=spec.edge_mode,
        top_k=int(top_k if top_k is not None else spec.default_top_k),
    )
    graph_level = compute_sensor_graph_level_features(values, observed_mask)
    node_context = compute_sensor_node_context_features(
        values=values,
        observed_mask=observed_mask,
        node_lats=loaded.node_lats,
        node_lons=loaded.node_lons,
        edge_src=edge_src,
        edge_dst=edge_dst,
        edge_weight=edge_weight,
        edge_distance_m=edge_distance_m,
    )
    node_temporal, node_temporal_names = _compute_node_temporal_features(
        values,
        observed_mask,
        time_bin_hours=float(loaded.time_bin_size),
    )
    graph_extra, graph_extra_names = _compute_graph_context_features(
        spec=spec,
        values=values,
        observed_mask=observed_mask,
        time_bin_hours=float(loaded.time_bin_size),
        extra=loaded.graph_context_features,
        extra_names=loaded.graph_context_feature_names,
    )
    node_extra, node_extra_names = _compute_node_context_features(
        spec=spec,
        values=values,
        observed_mask=observed_mask,
        time_bin_hours=float(loaded.time_bin_size),
        extra=loaded.node_context_features,
        extra_names=loaded.node_context_feature_names,
    )
    graph_level = np.concatenate([graph_level, graph_extra], axis=1).astype(np.float32, copy=False)
    node_context = np.concatenate([node_context, node_extra], axis=1).astype(np.float32, copy=False)
    times = pd.DatetimeIndex(frame.index)
    payload = {
        "source": np.asarray(source),
        "source_category": np.asarray(spec.category),
        "source_value_name": np.asarray(loaded.value_name),
        "city": np.asarray(spec.city),
        "time_bin_size": np.asarray(loaded.time_bin_size, dtype=np.float32),
        "bin_start_times": times.to_numpy(dtype="datetime64[ns]"),
        "node_ids": np.asarray(loaded.node_ids),
        "node_lats": loaded.node_lats.astype(np.float32, copy=False),
        "node_lons": loaded.node_lons.astype(np.float32, copy=False),
        "values": values.astype(np.float32, copy=False),
        "observed_mask": observed_mask.astype(bool, copy=False),
        "edge_src": edge_src.astype(np.int32, copy=False),
        "edge_dst": edge_dst.astype(np.int32, copy=False),
        "edge_weight": edge_weight.astype(np.float32, copy=False),
        "edge_distance_m": edge_distance_m.astype(np.float32, copy=False),
        "additional_time_feature_names": np.asarray(
            ["weekday", "hour", "month", "is_weekend", "hour_sin", "hour_cos", "weekday_sin", "weekday_cos"]
        ),
        "additional_time_features": sensor_additional_time_features(times),
        "node_temporal_feature_names": np.asarray(node_temporal_names),
        "node_temporal_features": node_temporal.astype(np.float32, copy=False),
        "graph_level_feature_names": np.asarray([*SENSOR_GRAPH_LEVEL_FEATURE_NAMES, *graph_extra_names]),
        "graph_level_features": graph_level,
        "node_context_feature_names": np.asarray([*SENSOR_NODE_CONTEXT_FEATURE_NAMES, *node_extra_names]),
        "node_context_features": node_context,
        "value_mean": np.asarray(float(np.nanmean(values)), dtype=np.float32),
        "value_std": np.asarray(float(np.nanstd(values)), dtype=np.float32),
        "source_url": np.asarray(spec.source_url),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and not force:
        raise FileExistsError(f"{output_path} exists; pass --force to overwrite")
    np.savez_compressed(output_path, **payload)
    return ContextualSensorGraphSummary(
        source=source,
        category=spec.category,
        city=spec.city,
        bins=int(values.shape[0]),
        nodes=int(values.shape[1]),
        directed_edges=int(edge_src.size),
        start_time=str(times.min()),
        end_time=str(times.max()),
        time_bin_size=float(loaded.time_bin_size),
        value_mean=float(np.nanmean(values)),
        value_std=float(np.nanstd(values)),
        missing_share=float(1.0 - observed_mask.mean()),
        node_temporal_features=int(node_temporal.shape[2]),
        node_context_features=int(node_context.shape[1]),
        graph_level_features=int(graph_level.shape[1]),
        output_path=str(output_path),
        source_url=spec.source_url,
    )


def _source(source: str) -> ContextualSensorSource:
    try:
        return CONTEXTUAL_SENSOR_SOURCES[source]
    except KeyError as exc:
        raise ValueError(f"Unknown contextual sensor source {source!r}; expected {sorted(CONTEXTUAL_SENSOR_SOURCES)}") from exc


def _compute_node_temporal_features(
    values: np.ndarray,
    observed_mask: np.ndarray,
    *,
    time_bin_hours: float,
) -> tuple[np.ndarray, tuple[str, ...]]:
    z_values = _zscore_values(values)
    missing = (~observed_mask).astype(np.float32)
    short, medium, long = _rolling_windows(time_bin_hours)
    frame = pd.DataFrame(z_values)
    miss_frame = pd.DataFrame(missing)
    roll_mean_short = frame.rolling(short, min_periods=1).mean().to_numpy(np.float32)
    roll_std_short = frame.rolling(short, min_periods=2).std().fillna(0.0).to_numpy(np.float32)
    roll_mean_medium = frame.rolling(medium, min_periods=1).mean().to_numpy(np.float32)
    roll_std_medium = frame.rolling(medium, min_periods=2).std().fillna(0.0).to_numpy(np.float32)
    roll_mean_long = frame.rolling(long, min_periods=1).mean().to_numpy(np.float32)
    roll_std_long = frame.rolling(long, min_periods=2).std().fillna(0.0).to_numpy(np.float32)
    delta_1 = frame.diff().fillna(0.0).to_numpy(np.float32)
    delta_short = (frame - frame.shift(short)).fillna(0.0).to_numpy(np.float32)
    missing_roll_medium = miss_frame.rolling(medium, min_periods=1).mean().to_numpy(np.float32)
    features = np.stack(
        [
            roll_mean_short,
            roll_std_short,
            roll_mean_medium,
            roll_std_medium,
            roll_mean_long,
            roll_std_long,
            delta_1,
            delta_short,
            missing,
            missing_roll_medium,
        ],
        axis=2,
    )
    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32), CONTEXTUAL_NODE_TEMPORAL_FEATURE_NAMES


def _compute_graph_context_features(
    *,
    spec: ContextualSensorSource,
    values: np.ndarray,
    observed_mask: np.ndarray,
    time_bin_hours: float,
    extra: np.ndarray | None,
    extra_names: tuple[str, ...],
) -> tuple[np.ndarray, tuple[str, ...]]:
    z_values = _zscore_values(values)
    graph_mean = pd.Series(np.nanmean(z_values, axis=1))
    missing = pd.Series((~observed_mask).mean(axis=1).astype(np.float32))
    short, medium, long = _rolling_windows(time_bin_hours)
    base = np.column_stack(
        [
            graph_mean.rolling(short, min_periods=1).mean(),
            graph_mean.rolling(short, min_periods=2).std().fillna(0.0),
            graph_mean.rolling(medium, min_periods=1).mean(),
            graph_mean.rolling(medium, min_periods=2).std().fillna(0.0),
            graph_mean.rolling(long, min_periods=1).mean(),
            graph_mean.rolling(long, min_periods=2).std().fillna(0.0),
            graph_mean.diff().fillna(0.0),
            missing.rolling(medium, min_periods=1).mean(),
            np.full(len(graph_mean), np.log1p(float(time_bin_hours)), dtype=np.float32),
            np.full(len(graph_mean), np.log1p(values.shape[1]), dtype=np.float32),
            *_constant_one_hot(len(graph_mean), spec.category, CONTEXTUAL_SENSOR_CATEGORIES),
            *_constant_one_hot(len(graph_mean), spec.edge_mode, CONTEXTUAL_EDGE_MODES),
        ]
    ).astype(np.float32)
    names = list(CONTEXTUAL_GRAPH_FEATURE_NAMES)
    if extra is not None:
        extra = np.asarray(extra, dtype=np.float32)
        if extra.shape[0] != base.shape[0]:
            raise ValueError(f"Graph extra feature row mismatch: {extra.shape[0]} vs {base.shape[0]}")
        base = np.concatenate([base, extra], axis=1).astype(np.float32, copy=False)
        names.extend(extra_names)
    return np.nan_to_num(base, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32), tuple(names)


def _compute_node_context_features(
    *,
    spec: ContextualSensorSource,
    values: np.ndarray,
    observed_mask: np.ndarray,
    time_bin_hours: float,
    extra: np.ndarray | None,
    extra_names: tuple[str, ...],
) -> tuple[np.ndarray, tuple[str, ...]]:
    clean = np.where(observed_mask, values, np.nan).astype(np.float32, copy=False)
    mean = np.nanmean(clean, axis=0)
    std = np.nanstd(clean, axis=0)
    p95 = np.nanpercentile(clean, 95, axis=0)
    delta = np.abs(np.diff(_fill_missing(values), axis=0, prepend=values[:1]))
    base = np.column_stack(
        [
            np.nanmean((clean == 0.0).astype(np.float32), axis=0),
            np.nanmean((clean > 0.0).astype(np.float32), axis=0),
            np.abs(_safe_divide(std, mean)),
            np.nanmean(delta, axis=0),
            _safe_divide(p95, np.abs(mean) + 1e-6),
            np.full(values.shape[1], np.log1p(float(time_bin_hours)), dtype=np.float32),
            *_constant_one_hot(values.shape[1], spec.category, CONTEXTUAL_SENSOR_CATEGORIES),
            *_constant_one_hot(values.shape[1], spec.edge_mode, CONTEXTUAL_EDGE_MODES),
        ]
    ).astype(np.float32)
    names = list(CONTEXTUAL_NODE_CONTEXT_FEATURE_NAMES)
    if extra is not None:
        extra = np.asarray(extra, dtype=np.float32)
        if extra.shape[0] != base.shape[0]:
            raise ValueError(f"Node extra feature row mismatch: {extra.shape[0]} vs {base.shape[0]}")
        base = np.concatenate([base, extra], axis=1).astype(np.float32, copy=False)
        names.extend(extra_names)
    return np.nan_to_num(base, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32), tuple(names)


def _rolling_windows(time_bin_hours: float) -> tuple[int, int, int]:
    if time_bin_hours >= 24.0:
        return 3, 7, 28
    if time_bin_hours <= 0.25:
        return 12, 288, 2016
    return (
        max(2, int(round(3.0 / max(time_bin_hours, 1e-6)))),
        max(3, int(round(24.0 / max(time_bin_hours, 1e-6)))),
        max(4, int(round(168.0 / max(time_bin_hours, 1e-6)))),
    )


def _zscore_values(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    mean = float(np.nanmean(values))
    std = max(float(np.nanstd(values)), 1e-6)
    return ((values - mean) / std).astype(np.float32)


def _constant_one_hot(rows: int, value: str, choices: tuple[str, ...]) -> list[np.ndarray]:
    return [np.full(rows, 1.0 if value == choice else 0.0, dtype=np.float32) for choice in choices]


def _safe_divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    numerator = np.asarray(numerator, dtype=np.float32)
    denominator = np.asarray(denominator, dtype=np.float32)
    result = np.zeros_like(numerator, dtype=np.float32)
    mask = np.abs(denominator) > 1e-6
    result[mask] = numerator[mask] / denominator[mask]
    return result


def _load_context_frame(
    spec: ContextualSensorSource,
    raw_path: Path,
    *,
    start: pd.Timestamp | None,
    end: pd.Timestamp | None,
    max_nodes: int | None,
) -> LoadedContextFrame:
    if spec.name == "uci_electricity":
        loaded = _load_uci_electricity(raw_path, max_nodes=max_nodes)
    elif spec.name == "beijing_air_quality":
        loaded = _load_beijing_air_quality(raw_path)
    elif spec.name == "opsd_renewables":
        loaded = _load_opsd_renewables(raw_path, max_nodes=max_nodes)
    elif spec.name == "jhu_covid_us_counties":
        loaded = _load_jhu_covid(raw_path, max_nodes=max_nodes)
    elif spec.name == "nasa_cmaps_fd001":
        loaded = _load_nasa_cmaps(raw_path)
    else:  # pragma: no cover
        raise ValueError(spec.name)
    frame = loaded.frame
    if getattr(frame.index, "tz", None) is not None:
        frame = frame.copy()
        frame.index = frame.index.tz_convert(None)
    keep_mask = np.ones(len(frame), dtype=bool)
    if start is not None:
        keep_mask &= (frame.index >= start).to_numpy() if hasattr(frame.index >= start, "to_numpy") else np.asarray(frame.index >= start)
    if end is not None:
        keep_mask &= (frame.index < end).to_numpy() if hasattr(frame.index < end, "to_numpy") else np.asarray(frame.index < end)
    frame = frame.loc[keep_mask]
    graph_context_features = loaded.graph_context_features
    if graph_context_features is not None:
        graph_context_features = np.asarray(graph_context_features, dtype=np.float32)[keep_mask]
    return LoadedContextFrame(
        frame=frame,
        node_ids=loaded.node_ids,
        node_lats=loaded.node_lats,
        node_lons=loaded.node_lons,
        time_bin_size=loaded.time_bin_size,
        value_name=loaded.value_name,
        node_context_features=loaded.node_context_features,
        node_context_feature_names=loaded.node_context_feature_names,
        graph_context_features=graph_context_features,
        graph_context_feature_names=loaded.graph_context_feature_names,
    )


def _load_uci_electricity(path: Path, *, max_nodes: int | None) -> LoadedContextFrame:
    with zipfile.ZipFile(path) as archive:
        member = next(name for name in archive.namelist() if name.lower().endswith(".txt"))
        with archive.open(member) as handle:
            frame = pd.read_csv(handle, sep=";", decimal=",", index_col=0)
    frame.index = pd.to_datetime(frame.index, errors="coerce")
    frame = frame.loc[frame.index.notna()]
    frame = frame.dropna(axis=1, how="all")
    frame = frame.loc[:, ~frame.columns.astype(str).str.startswith("Unnamed")]
    frame = frame.apply(pd.to_numeric, errors="coerce").resample("1h").mean()
    means = frame.mean(skipna=True).sort_values(ascending=False)
    if max_nodes:
        means = means.head(int(max_nodes))
    frame = frame[[str(col) for col in means.index]]
    lats, lons = _circle_layout(frame.shape[1])
    node_extra = np.column_stack(
        [
            _safe_divide(frame.quantile(0.10).to_numpy(np.float32), frame.mean().to_numpy(np.float32)),
            _safe_divide(frame.max().to_numpy(np.float32), frame.mean().to_numpy(np.float32)),
            _safe_divide(
                frame.loc[frame.index.weekday < 5].mean().to_numpy(np.float32),
                frame.loc[frame.index.weekday >= 5].mean().to_numpy(np.float32),
            ),
        ]
    ).astype(np.float32)
    return LoadedContextFrame(
        frame=frame,
        node_ids=[str(col) for col in frame.columns],
        node_lats=lats,
        node_lons=lons,
        time_bin_size=1.0,
        value_name="electricity_load",
        node_context_features=node_extra,
        node_context_feature_names=(
            "ctx_electricity_baseload_ratio",
            "ctx_electricity_peak_to_mean",
            "ctx_electricity_weekday_weekend_ratio",
        ),
    )


def _load_beijing_air_quality(path: Path) -> LoadedContextFrame:
    station_frames = []
    with zipfile.ZipFile(path) as archive:
        members = [name for name in archive.namelist() if name.lower().endswith(".csv") and "PRSA" in name]
        if not members:
            inner_name = next(name for name in archive.namelist() if name.lower().endswith(".zip") and "PRSA" in name)
            with archive.open(inner_name) as nested_handle:
                nested_bytes = nested_handle.read()
            import io

            with zipfile.ZipFile(io.BytesIO(nested_bytes)) as nested:
                members = [name for name in nested.namelist() if name.lower().endswith(".csv") and "PRSA" in name]
                for member in sorted(members):
                    with nested.open(member) as handle:
                        station_frames.append(_read_beijing_station_frame(member, handle))
        else:
            for member in sorted(members):
                with archive.open(member) as handle:
                    station_frames.append(_read_beijing_station_frame(member, handle))
    station_names = [name for name, _, _, _ in station_frames]
    frame = pd.concat([series for _, series, _, _ in station_frames], axis=1).sort_index()
    covariate_names = (
        "ctx_air_mean_pm10",
        "ctx_air_mean_so2",
        "ctx_air_mean_no2",
        "ctx_air_mean_co",
        "ctx_air_mean_o3",
        "ctx_air_mean_temp",
        "ctx_air_mean_pres",
        "ctx_air_mean_dewp",
        "ctx_air_mean_rain",
        "ctx_air_mean_wspm",
    )
    node_extra = np.vstack([covariates for _, _, covariates, _ in station_frames]).astype(np.float32)
    graph_weather_names = (
        "ctx_air_graph_temp_mean",
        "ctx_air_graph_pres_mean",
        "ctx_air_graph_dewp_mean",
        "ctx_air_graph_rain_mean",
        "ctx_air_graph_wspm_mean",
    )
    graph_weather_frames = []
    for column in ("TEMP", "PRES", "DEWP", "RAIN", "WSPM"):
        parts = [weather[column] for _, _, _, weather in station_frames]
        graph_weather_frames.append(pd.concat(parts, axis=1).mean(axis=1).reindex(frame.index).to_numpy(np.float32))
    coords = [BEIJING_STATION_COORDS.get(station, (39.9, 116.4)) for station in station_names]
    return LoadedContextFrame(
        frame=frame,
        node_ids=station_names,
        node_lats=np.asarray([lat for lat, _ in coords], dtype=np.float32),
        node_lons=np.asarray([lon for _, lon in coords], dtype=np.float32),
        time_bin_size=1.0,
        value_name="pm25",
        node_context_features=node_extra,
        node_context_feature_names=covariate_names,
        graph_context_features=np.column_stack(graph_weather_frames).astype(np.float32),
        graph_context_feature_names=graph_weather_names,
    )


def _load_opsd_renewables(path: Path, *, max_nodes: int | None) -> LoadedContextFrame:
    frame = pd.read_csv(path, parse_dates=["utc_timestamp"])
    frame = frame.set_index("utc_timestamp")
    columns = [
        col
        for col in frame.columns
        if col.endswith("_generation_actual") and ("solar" in col or "wind" in col)
    ]
    data = frame[columns].apply(pd.to_numeric, errors="coerce")
    data = data.loc[:, data.notna().mean() >= 0.5]
    data = data.loc[:, data.mean(skipna=True) > 0.0]
    means = data.mean(skipna=True).sort_values(ascending=False)
    if max_nodes:
        means = means.head(int(max_nodes))
    data = data[list(means.index)]
    lats = []
    lons = []
    for col in data.columns:
        country = col.split("_", 1)[0]
        lat, lon = COUNTRY_COORDS.get(country, (50.0, 10.0))
        jitter = _renewable_jitter(col)
        lats.append(lat + jitter[0])
        lons.append(lon + jitter[1])
    node_extra = np.asarray(
        [
            [
                1.0 if "solar" in col else 0.0,
                1.0 if "wind_onshore" in col else 0.0,
                1.0 if "wind_offshore" in col else 0.0,
                float(np.nanmax(data[col].to_numpy(np.float32))),
                float(np.nanmean(data[col].to_numpy(np.float32))),
            ]
            for col in data.columns
        ],
        dtype=np.float32,
    )
    solar_cols = [col for col in data.columns if "solar" in col]
    wind_cols = [col for col in data.columns if "wind" in col]
    total = data.sum(axis=1).to_numpy(np.float32)
    solar = data[solar_cols].sum(axis=1).to_numpy(np.float32) if solar_cols else np.zeros(len(data), dtype=np.float32)
    wind = data[wind_cols].sum(axis=1).to_numpy(np.float32) if wind_cols else np.zeros(len(data), dtype=np.float32)
    graph_extra = np.column_stack([solar, wind, _safe_divide(solar, total), _safe_divide(wind, total)]).astype(np.float32)
    return LoadedContextFrame(
        frame=data,
        node_ids=[str(col) for col in data.columns],
        node_lats=np.asarray(lats, dtype=np.float32),
        node_lons=np.asarray(lons, dtype=np.float32),
        time_bin_size=1.0,
        value_name="solar_wind_generation_actual",
        node_context_features=node_extra,
        node_context_feature_names=(
            "ctx_renewable_is_solar",
            "ctx_renewable_is_wind_onshore",
            "ctx_renewable_is_wind_offshore",
            "ctx_renewable_max_generation",
            "ctx_renewable_mean_generation",
        ),
        graph_context_features=graph_extra,
        graph_context_feature_names=(
            "ctx_renewable_graph_solar_generation",
            "ctx_renewable_graph_wind_generation",
            "ctx_renewable_graph_solar_share",
            "ctx_renewable_graph_wind_share",
        ),
    )


def _load_jhu_covid(path: Path, *, max_nodes: int | None) -> LoadedContextFrame:
    frame = pd.read_csv(path)
    date_cols = [col for col in frame.columns if re.match(r"^\d{1,2}/\d{1,2}/\d{2}$", str(col))]
    frame = frame[(frame["Country_Region"] == "US") & frame["Lat"].notna() & frame["Long_"].notna()].copy()
    frame = frame[~frame["Admin2"].fillna("").str.contains("Unassigned|Out of", case=False, regex=True)]
    frame[date_cols] = frame[date_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    frame = frame.sort_values(date_cols[-1], ascending=False)
    if max_nodes:
        frame = frame.head(int(max_nodes))
    cumulative = frame[date_cols].to_numpy(np.float32)
    daily = np.diff(cumulative, axis=1, prepend=cumulative[:, :1])
    daily = np.clip(daily, 0.0, None)
    times = pd.to_datetime(date_cols, format="%m/%d/%y")
    node_ids = [
        f"{int(fips):05d}_{county}_{state}" if np.isfinite(fips) else f"{county}_{state}"
        for fips, county, state in zip(frame["FIPS"].to_numpy(float), frame["Admin2"].astype(str), frame["Province_State"].astype(str))
    ]
    population = pd.to_numeric(frame.get("Population", pd.Series(np.nan, index=frame.index)), errors="coerce").fillna(0.0).to_numpy(np.float32)
    final_cases = cumulative[:, -1].astype(np.float32)
    node_extra = np.column_stack(
        [
            np.log1p(population),
            _safe_divide(final_cases, population) * 100_000.0,
            np.log1p(final_cases),
        ]
    ).astype(np.float32)
    total_daily = daily.sum(axis=0).astype(np.float32)
    graph_extra = np.column_stack([total_daily, np.log1p(total_daily)]).astype(np.float32)
    return LoadedContextFrame(
        frame=pd.DataFrame(daily.T, index=times, columns=node_ids),
        node_ids=node_ids,
        node_lats=frame["Lat"].to_numpy(np.float32),
        node_lons=frame["Long_"].to_numpy(np.float32),
        time_bin_size=24.0,
        value_name="daily_confirmed_cases",
        node_context_features=node_extra,
        node_context_feature_names=(
            "ctx_epi_population_log1p",
            "ctx_epi_final_cases_per_100k",
            "ctx_epi_final_cases_log1p",
        ),
        graph_context_features=graph_extra,
        graph_context_feature_names=("ctx_epi_us_daily_cases_total", "ctx_epi_us_daily_cases_log1p"),
    )


def _load_nasa_cmaps(path: Path) -> LoadedContextFrame:
    with zipfile.ZipFile(path) as archive:
        members = [name for name in archive.namelist() if name.endswith("train_FD001.txt")]
        if members:
            member = members[0]
            with archive.open(member) as handle:
                frame = pd.read_csv(handle, sep=r"\s+", header=None)
        else:
            inner_name = next(name for name in archive.namelist() if name.endswith("CMAPSSData.zip"))
            with archive.open(inner_name) as nested_handle:
                nested_bytes = nested_handle.read()
            import io

            with zipfile.ZipFile(io.BytesIO(nested_bytes)) as nested:
                member = next(name for name in nested.namelist() if name.endswith("train_FD001.txt"))
                with nested.open(member) as handle:
                    frame = pd.read_csv(handle, sep=r"\s+", header=None)
    columns = ["unit", "cycle", "setting_1", "setting_2", "setting_3", *[f"sensor_{idx:02d}" for idx in range(1, 22)]]
    frame = frame.iloc[:, : len(columns)]
    frame.columns = columns
    sensor_cols = [col for col in frame.columns if col.startswith("sensor_")]
    data = frame.groupby("cycle")[sensor_cols].mean().sort_index()
    settings = frame.groupby("cycle")[["setting_1", "setting_2", "setting_3"]].mean().sort_index()
    times = pd.date_range("2000-01-01", periods=len(data), freq="h")
    data.index = times
    settings.index = times
    lats, lons = _circle_layout(data.shape[1])
    trend = data.apply(lambda col: np.polyfit(np.arange(len(col), dtype=np.float32), col.to_numpy(np.float32), 1)[0]).to_numpy(np.float32)
    node_extra = np.column_stack(
        [
            np.linspace(0.0, 1.0, len(sensor_cols), dtype=np.float32),
            trend,
            np.abs(trend),
            data.std().to_numpy(np.float32),
        ]
    ).astype(np.float32)
    return LoadedContextFrame(
        frame=data,
        node_ids=sensor_cols,
        node_lats=lats,
        node_lons=lons,
        time_bin_size=1.0,
        value_name="mean_sensor_reading_by_cycle",
        node_context_features=node_extra,
        node_context_feature_names=(
            "ctx_industrial_sensor_index_norm",
            "ctx_industrial_sensor_linear_trend",
            "ctx_industrial_sensor_abs_trend",
            "ctx_industrial_sensor_std",
        ),
        graph_context_features=settings.to_numpy(np.float32),
        graph_context_feature_names=(
            "ctx_industrial_setting_1_mean",
            "ctx_industrial_setting_2_mean",
            "ctx_industrial_setting_3_mean",
        ),
    )


def _build_edges(
    values: np.ndarray,
    node_lats: np.ndarray,
    node_lons: np.ndarray,
    *,
    mode: str,
    top_k: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if mode == "geographic":
        distance = _haversine_matrix(node_lats, node_lons)
        return _knn_edges_from_distance(distance, top_k=top_k)
    if mode == "correlation":
        clean = _fill_missing(values)
        corr = _correlation_matrix(clean)
        score = np.abs(corr)
        np.fill_diagonal(score, -np.inf)
        distance = (1.0 - np.clip(score, 0.0, 1.0)) * 100_000.0 + 1.0
        src, dst, dist, _ = _knn_edges_from_distance(distance, top_k=top_k)
        weight = np.clip(score[src, dst], 1e-3, 1.0).astype(np.float32)
        return src, dst, dist, weight
    raise ValueError(f"Unknown edge mode {mode!r}")


def _correlation_matrix(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    centered = values - values.mean(axis=0, keepdims=True)
    std = centered.std(axis=0, ddof=1)
    valid = std > 1e-12
    corr = np.zeros((values.shape[1], values.shape[1]), dtype=np.float32)
    if valid.any() and values.shape[0] > 1:
        normalized = centered[:, valid] / std[valid]
        local = (normalized.T @ normalized) / max(values.shape[0] - 1, 1)
        corr[np.ix_(valid, valid)] = np.clip(local, -1.0, 1.0).astype(np.float32)
    return corr


def _knn_edges_from_distance(distance: np.ndarray, *, top_k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = int(distance.shape[0])
    src = []
    dst = []
    dist = []
    for i in range(n):
        order = np.argsort(distance[i])
        neighbors = [j for j in order if j != i and np.isfinite(distance[i, j])][: max(1, min(top_k, n - 1))]
        for j in neighbors:
            src.append(i)
            dst.append(j)
            dist.append(max(float(distance[i, j]), 1.0))
    edge_src = np.asarray(src, dtype=np.int32)
    edge_dst = np.asarray(dst, dtype=np.int32)
    edge_distance = np.asarray(dist, dtype=np.float32)
    sigma = max(float(np.nanmedian(edge_distance)), 1.0)
    weight = np.exp(-edge_distance / sigma).astype(np.float32)
    return edge_src, edge_dst, edge_distance, np.clip(weight, 1e-3, 1.0)


def _haversine_matrix(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    lat_rad = np.radians(lat.astype(np.float64))
    lon_rad = np.radians(lon.astype(np.float64))
    dlat = lat_rad[:, None] - lat_rad[None, :]
    dlon = lon_rad[:, None] - lon_rad[None, :]
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat_rad[:, None]) * np.cos(lat_rad[None, :]) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return (6_371_000.0 * c).astype(np.float32)


def _fill_missing(values: np.ndarray) -> np.ndarray:
    frame = pd.DataFrame(values)
    frame = frame.interpolate(limit_direction="both").ffill().bfill()
    return frame.fillna(0.0).to_numpy(np.float32)


def _circle_layout(n: int) -> tuple[np.ndarray, np.ndarray]:
    angles = np.linspace(0.0, 2.0 * math.pi, int(n), endpoint=False)
    return np.sin(angles).astype(np.float32), np.cos(angles).astype(np.float32)


def _station_name_from_member(member: str) -> str:
    name = Path(member).stem
    name = name.replace("PRSA_Data_", "")
    return name.split("_", 1)[0]


def _read_beijing_station_frame(member: str, handle) -> tuple[str, pd.Series, np.ndarray, pd.DataFrame]:
    station = _station_name_from_member(member)
    frame = pd.read_csv(handle)
    time = pd.to_datetime(frame[["year", "month", "day", "hour"]], errors="coerce")
    pm25 = pd.Series(pd.to_numeric(frame["PM2.5"], errors="coerce").to_numpy(np.float32), index=time, name=station)
    node_columns = ("PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM")
    covariates = np.asarray([pd.to_numeric(frame[column], errors="coerce").mean() for column in node_columns], dtype=np.float32)
    weather = pd.DataFrame(
        {
            column: pd.to_numeric(frame[column], errors="coerce").to_numpy(np.float32)
            for column in ("TEMP", "PRES", "DEWP", "RAIN", "WSPM")
        },
        index=time,
    )
    return station, pm25, covariates, weather


def _renewable_jitter(column: str) -> tuple[float, float]:
    if "solar" in column:
        return 0.0, 0.0
    if "offshore" in column:
        return 0.25, 0.25
    return -0.2, -0.2


def write_contextual_sensor_manifest(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        fieldnames = ["source", "category", "url", "local_path", "source_url"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
