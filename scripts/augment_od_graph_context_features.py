#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from routenam.data.od_graph import (  # noqa: E402
    BASE_GRAPH_LEVEL_FEATURE_NAMES,
    OD_NODE_CONTEXT_FEATURE_NAMES,
    _precompute_base_graph_level_features,
    _precompute_od_node_context_features,
)


WEATHER_FEATURE_NAMES = (
    "weather_temp_c",
    "weather_dwpt_c",
    "weather_rhum",
    "weather_prcp_mm",
    "weather_snow_mm",
    "weather_wspd_kmh",
    "weather_wpgt_kmh",
    "weather_pres_hpa",
)

CALENDAR_FEATURE_NAMES = (
    "calendar_is_weekend",
    "calendar_is_us_federal_holiday",
    "calendar_is_holiday_eve",
    "calendar_is_holiday_after",
    "calendar_business_hour",
    "calendar_day_of_year_sin",
    "calendar_day_of_year_cos",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Append graph-level context features, optionally Meteostat weather, to an OD graph .npz artifact."
    )
    parser.add_argument("--input_path", type=Path, required=True)
    parser.add_argument("--output_path", type=Path, default=None)
    parser.add_argument("--force", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--graph_level_feature_transform", choices=["log1p", "linear"], default="log1p")
    parser.add_argument("--node_context_feature_transform", choices=["log1p", "linear"], default="log1p")
    parser.add_argument("--include_weather", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include_calendar", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include_node_context", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--weather_lat", type=float, default=None)
    parser.add_argument("--weather_lon", type=float, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_path = args.output_path or args.input_path.with_name(args.input_path.stem + "_context.npz")
    if output_path.exists() and not args.force:
        raise FileExistsError(f"{output_path} exists; pass --force to overwrite")
    loaded = np.load(args.input_path)
    data = {name: loaded[name] for name in loaded.files}
    base = _precompute_base_graph_level_features(data, transform=args.graph_level_feature_transform)
    names = list(BASE_GRAPH_LEVEL_FEATURE_NAMES)
    features = [base]

    if args.include_weather:
        lat, lon = _weather_point(data, lat=args.weather_lat, lon=args.weather_lon)
        weather = _fetch_meteostat_weather(data["bin_start_times"], lat=lat, lon=lon)
        features.append(weather)
        names.extend(WEATHER_FEATURE_NAMES)

    if args.include_calendar:
        calendar = _calendar_features(data["bin_start_times"])
        features.append(calendar)
        names.extend(CALENDAR_FEATURE_NAMES)

    data["graph_level_features"] = np.concatenate(features, axis=1).astype(np.float32, copy=False)
    data["graph_level_feature_names"] = np.asarray(names)
    if args.include_node_context:
        data["node_context_features"] = _precompute_od_node_context_features(
            data,
            transform=args.node_context_feature_transform,
        )
        data["node_context_feature_names"] = np.asarray(OD_NODE_CONTEXT_FEATURE_NAMES)
    data["graph_level_context_source"] = np.asarray(
        "base_od_graph"
        + ("+meteostat" if args.include_weather else "")
        + ("+calendar" if args.include_calendar else "")
        + ("+node_context" if args.include_node_context else "")
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **data)
    print(
        f"Wrote {output_path}; graph_level_features={data['graph_level_features'].shape}; "
        f"names={len(names)}; "
        f"node_context_features={data.get('node_context_features', np.empty((0, 0))).shape}",
        flush=True,
    )
    return 0


def _weather_point(data: dict[str, np.ndarray], *, lat: float | None, lon: float | None) -> tuple[float, float]:
    if lat is not None and lon is not None:
        return float(lat), float(lon)
    lat_borders = np.asarray(data["lat_borders"], dtype=np.float64)
    lon_borders = np.asarray(data["lon_borders"], dtype=np.float64)
    return float(np.mean(lat_borders)), float(np.mean(lon_borders))


def _fetch_meteostat_weather(bin_start_times: np.ndarray, *, lat: float, lon: float) -> np.ndarray:
    try:
        from meteostat import Hourly, Point
    except ImportError as exc:
        raise ImportError("Meteostat weather augmentation requires the optional 'meteostat' dependency") from exc

    times = pd.to_datetime(bin_start_times)
    start = times.min().to_pydatetime()
    end = (times.max() + _bin_delta(times)).to_pydatetime()
    weather = Hourly(Point(lat, lon), start, end).fetch()
    if weather.empty:
        raise ValueError(f"Meteostat returned no weather data for lat={lat:.5f}, lon={lon:.5f}")
    selected = weather.reindex(columns=["temp", "dwpt", "rhum", "prcp", "snow", "wspd", "wpgt", "pres"])
    selected = selected.astype(np.float32)
    aligned = selected.reindex(times)
    if aligned.isna().any().any():
        hourly = selected.sort_index()
        aligned = hourly.reindex(hourly.index.union(times)).sort_index().interpolate(method="time").reindex(times)
        aligned = aligned.ffill().bfill()
    return aligned.fillna(0.0).to_numpy(dtype=np.float32)


def _calendar_features(bin_start_times: np.ndarray) -> np.ndarray:
    times = pd.to_datetime(bin_start_times)
    dates = pd.Series(times.date, index=times)
    holidays = _us_federal_holiday_dates(range(int(times.year.min()), int(times.year.max()) + 1))
    holiday_series = dates.isin(holidays).astype(np.float32)
    holiday_eve = dates.isin({date - timedelta(days=1) for date in holidays}).astype(np.float32)
    holiday_after = dates.isin({date + timedelta(days=1) for date in holidays}).astype(np.float32)
    weekday = times.weekday.to_numpy(dtype=np.float32)
    hour = times.hour.to_numpy(dtype=np.float32)
    is_weekend = (weekday >= 5).astype(np.float32)
    business_hour = ((weekday < 5) & (hour >= 7) & (hour < 19)).astype(np.float32)
    day_of_year = times.dayofyear.to_numpy(dtype=np.float32)
    leap_norm = np.where(times.is_leap_year, 366.0, 365.0).astype(np.float32)
    angle = 2.0 * np.pi * day_of_year / leap_norm
    return np.column_stack(
        [
            is_weekend,
            holiday_series.to_numpy(dtype=np.float32),
            holiday_eve.to_numpy(dtype=np.float32),
            holiday_after.to_numpy(dtype=np.float32),
            business_hour,
            np.sin(angle).astype(np.float32),
            np.cos(angle).astype(np.float32),
        ]
    ).astype(np.float32, copy=False)


def _us_federal_holiday_dates(years) -> set[object]:
    dates: set[object] = set()
    for year in years:
        dates.add(_observed(pd.Timestamp(year=year, month=1, day=1)).date())
        dates.add(_nth_weekday(year, 1, 0, 3).date())  # Martin Luther King Jr. Day
        dates.add(_nth_weekday(year, 2, 0, 3).date())  # Washington's Birthday
        dates.add(_last_weekday(year, 5, 0).date())  # Memorial Day
        dates.add(_observed(pd.Timestamp(year=year, month=6, day=19)).date())
        dates.add(_observed(pd.Timestamp(year=year, month=7, day=4)).date())
        dates.add(_nth_weekday(year, 9, 0, 1).date())  # Labor Day
        dates.add(_nth_weekday(year, 10, 0, 2).date())  # Columbus Day
        dates.add(_observed(pd.Timestamp(year=year, month=11, day=11)).date())
        dates.add(_nth_weekday(year, 11, 3, 4).date())  # Thanksgiving
        dates.add(_observed(pd.Timestamp(year=year, month=12, day=25)).date())
    return dates


def _observed(day: pd.Timestamp) -> pd.Timestamp:
    if day.weekday() == 5:
        return day - pd.Timedelta(days=1)
    if day.weekday() == 6:
        return day + pd.Timedelta(days=1)
    return day


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> pd.Timestamp:
    day = pd.Timestamp(year=year, month=month, day=1)
    offset = (weekday - day.weekday()) % 7
    return day + pd.Timedelta(days=offset + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> pd.Timestamp:
    day = pd.Timestamp(year=year, month=month, day=1) + pd.offsets.MonthEnd(0)
    offset = (day.weekday() - weekday) % 7
    return day - pd.Timedelta(days=offset)


def _bin_delta(times: pd.DatetimeIndex) -> pd.Timedelta:
    if len(times) < 2:
        return pd.Timedelta(hours=1)
    deltas = pd.Series(times[1:] - times[:-1])
    return deltas.mode().iloc[0] if not deltas.empty else pd.Timedelta(hours=1)


if __name__ == "__main__":
    raise SystemExit(main())
