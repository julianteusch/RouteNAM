from __future__ import annotations

import csv
import math
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
from urllib.parse import quote
from urllib.request import Request, urlopen
from xml.etree import ElementTree

import numpy as np
import pandas as pd
from pyproj import Transformer

from routenam.data.od_graph import (
    BASE_GRAPH_LEVEL_FEATURE_NAMES,
    ODGraphSummary,
    _precompute_base_graph_level_features,
    additional_time_features,
)


@dataclass(frozen=True)
class PublicMobilitySource:
    name: str
    city: str
    bucket_url: str | None
    key_template: str | None
    direct_url_template: str | None
    trip_format: str
    source_url: str
    notes: str


PUBLIC_MOBILITY_SOURCES: dict[str, PublicMobilitySource] = {
    "citibike": PublicMobilitySource(
        name="citibike",
        city="NewYork",
        bucket_url="https://s3.amazonaws.com/tripdata",
        key_template="{yyyymm}-citibike-tripdata",
        direct_url_template=None,
        trip_format="coordinate_csv_zip",
        source_url="https://citibikenyc.com/system-data",
        notes="NYC Citi Bike monthly trip history. Files are large; use --months sparingly for first runs.",
    ),
    "citibike_jc": PublicMobilitySource(
        name="citibike_jc",
        city="JerseyCity",
        bucket_url="https://s3.amazonaws.com/tripdata",
        key_template="JC-{yyyymm}-citibike-tripdata",
        direct_url_template=None,
        trip_format="coordinate_csv_zip",
        source_url="https://citibikenyc.com/system-data",
        notes="Jersey City Citi Bike subset, useful for smaller smoke benchmarks.",
    ),
    "divvy": PublicMobilitySource(
        name="divvy",
        city="Chicago",
        bucket_url="https://divvy-tripdata.s3.amazonaws.com",
        key_template="{yyyymm}-divvy-tripdata",
        direct_url_template=None,
        trip_format="coordinate_csv_zip",
        source_url="https://divvybikes.com/system-data",
        notes="Chicago Divvy monthly trip history.",
    ),
    "capital_bikeshare": PublicMobilitySource(
        name="capital_bikeshare",
        city="WashingtonDC",
        bucket_url="https://s3.amazonaws.com/capitalbikeshare-data",
        key_template="{yyyymm}-capitalbikeshare-tripdata",
        direct_url_template=None,
        trip_format="coordinate_csv_zip",
        source_url="https://capitalbikeshare.com/system-data",
        notes="Washington DC Capital Bikeshare monthly trip history.",
    ),
    "nyc_tlc_yellow": PublicMobilitySource(
        name="nyc_tlc_yellow",
        city="NewYork",
        bucket_url=None,
        key_template=None,
        direct_url_template="https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_{yyyy}-{mm}.parquet",
        trip_format="taxi_zone_parquet",
        source_url="https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page",
        notes="Download supported. OD-graph conversion needs the taxi-zone adapter.",
    ),
    "nyc_tlc_fhvhv": PublicMobilitySource(
        name="nyc_tlc_fhvhv",
        city="NewYork",
        bucket_url=None,
        key_template=None,
        direct_url_template="https://d37ci6vzurychx.cloudfront.net/trip-data/fhvhv_tripdata_{yyyy}-{mm}.parquet",
        trip_format="taxi_zone_parquet",
        source_url="https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page",
        notes="Download supported. Files are very large and conversion needs the taxi-zone adapter.",
    ),
}

TLC_TAXI_ZONES_URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip"


def parse_months(values: Iterable[str]) -> list[str]:
    months: list[str] = []
    for value in values:
        text = str(value).strip()
        if len(text) == 7 and text[4] == "-":
            text = text.replace("-", "")
        if len(text) != 6 or not text.isdigit():
            raise ValueError(f"Expected YYYYMM or YYYY-MM month, got {value!r}")
        month = int(text[4:6])
        if month < 1 or month > 12:
            raise ValueError(f"Invalid month in {value!r}")
        months.append(text)
    return months


def list_monthly_files(source: str, months: Iterable[str]) -> list[dict[str, str]]:
    spec = _source(source)
    files: list[dict[str, str]] = []
    if spec.direct_url_template is not None:
        for yyyymm in parse_months(months):
            files.append(
                {
                    "source": spec.name,
                    "month": yyyymm,
                    "url": spec.direct_url_template.format(yyyy=yyyymm[:4], mm=yyyymm[4:6], yyyymm=yyyymm),
                    "filename": Path(spec.direct_url_template.format(yyyy=yyyymm[:4], mm=yyyymm[4:6], yyyymm=yyyymm)).name,
                    "format": spec.trip_format,
                }
            )
        return files

    if spec.bucket_url is None or spec.key_template is None:
        raise ValueError(f"Source {source!r} does not define bucket listing information")
    available = _list_bucket_keys(spec.bucket_url)
    for yyyymm in parse_months(months):
        prefix = spec.key_template.format(yyyymm=yyyymm, yyyy=yyyymm[:4], mm=yyyymm[4:6])
        matches = sorted(key for key in available if key.startswith(prefix) and key.lower().endswith(".zip"))
        if not matches:
            raise FileNotFoundError(f"No public file found for source={source} month={yyyymm} prefix={prefix!r}")
        key = matches[0]
        files.append(
            {
                "source": spec.name,
                "month": yyyymm,
                "url": f"{spec.bucket_url.rstrip('/')}/{quote(key)}",
                "filename": Path(key).name,
                "format": spec.trip_format,
            }
        )
    return files


def download_monthly_files(
    source: str,
    months: Iterable[str],
    output_dir: Path,
    *,
    force: bool = False,
    dry_run: bool = False,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    files = list_monthly_files(source, months)
    local_paths: list[Path] = []
    for item in files:
        path = output_dir / item["filename"]
        local_paths.append(path)
        if dry_run:
            print(f"{item['url']} -> {path}")
            continue
        if path.exists() and not force:
            print(f"exists: {path}")
            continue
        _download_file(item["url"], path)
    if not dry_run:
        _write_download_manifest(output_dir / f"{source}_downloads.csv", files, local_paths)
    return local_paths


def download_tlc_taxi_zones(output_dir: Path, *, force: bool = False) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "taxi_zones.zip"
    if path.exists() and not force:
        print(f"exists: {path}")
        return path
    _download_file(TLC_TAXI_ZONES_URL, path)
    return path


def build_public_coordinate_od_graph(
    *,
    source: str,
    trip_paths: list[Path],
    output_path: Path,
    city: str | None,
    start: pd.Timestamp,
    end: pd.Timestamp,
    time_bin_size: float,
    grid_cell_size: int,
    quantile_low: float = 0.01,
    quantile_high: float = 0.99,
    near_trip_radius_m: float = 100.0,
    near_trip_policy: str = "self_loop",
    min_distance_m: float = 0.0,
    min_duration_s: float = 30.0,
    max_duration_s: float = 4 * 60 * 60,
    chunksize: int = 250_000,
    max_rows: int = 0,
    force: bool = False,
) -> ODGraphSummary:
    if near_trip_policy not in {"self_loop", "drop", "keep"}:
        raise ValueError("near_trip_policy must be one of: self_loop, drop, keep")
    if output_path.exists() and not force:
        raise FileExistsError(f"{output_path} exists; pass --force to overwrite")
    spec = _source(source)
    if spec.trip_format != "coordinate_csv_zip":
        raise ValueError(f"Source {source!r} has format {spec.trip_format}; this builder needs coordinate_csv_zip")
    filtered = _collect_filtered_coordinate_trips(
        trip_paths,
        source=source,
        start=start,
        end=end,
        min_distance_m=min_distance_m,
        min_duration_s=min_duration_s,
        max_duration_s=max_duration_s,
        chunksize=chunksize,
        max_rows=max_rows,
    )
    if filtered.empty:
        raise ValueError("No trips left after filtering")
    lon_min, lon_max, lat_min, lat_max = _bounds_from_trips(filtered, quantile_low, quantile_high)
    lon_borders, lat_borders = _make_metric_grid_borders(lon_min, lon_max, lat_min, lat_max, grid_cell_size)
    return _materialize_coordinate_od_graph(
        filtered,
        source=source,
        city=city or spec.city,
        time_bin_size=time_bin_size,
        start=start,
        end=end,
        output_path=output_path,
        lon_borders=lon_borders,
        lat_borders=lat_borders,
        grid_cell_size=grid_cell_size,
        near_trip_radius_m=near_trip_radius_m,
        near_trip_policy=near_trip_policy,
        force=force,
    )


def build_tlc_zone_od_graph(
    *,
    source: str,
    trip_paths: list[Path],
    taxi_zones_path: Path,
    output_path: Path,
    city: str = "NewYork",
    start: pd.Timestamp,
    end: pd.Timestamp,
    time_bin_size: float,
    grid_cell_size: int = 1000,
    chunksize: int = 250_000,
    max_rows: int = 0,
    min_distance_m: float = 0.0,
    min_duration_s: float = 30.0,
    max_duration_s: float = 4 * 60 * 60,
    force: bool = False,
) -> ODGraphSummary:
    spec = _source(source)
    if spec.trip_format != "taxi_zone_parquet":
        raise ValueError(f"Source {source!r} has format {spec.trip_format}; this builder needs taxi_zone_parquet")
    if output_path.exists() and not force:
        raise FileExistsError(f"{output_path} exists; pass --force to overwrite")
    zones = _load_taxi_zone_geometries(taxi_zones_path)
    trips = _collect_filtered_tlc_trips(
        trip_paths,
        start=start,
        end=end,
        min_distance_m=min_distance_m,
        min_duration_s=min_duration_s,
        max_duration_s=max_duration_s,
        chunksize=chunksize,
        max_rows=max_rows,
    )
    if trips.empty:
        raise ValueError("No TLC trips left after filtering")
    return _materialize_zone_od_graph(
        trips,
        zones=zones,
        source=source,
        city=city,
        time_bin_size=time_bin_size,
        start=start,
        end=end,
        output_path=output_path,
        grid_cell_size=grid_cell_size,
        force=force,
    )


def _source(name: str) -> PublicMobilitySource:
    try:
        return PUBLIC_MOBILITY_SOURCES[name]
    except KeyError as exc:
        raise ValueError(f"Unknown source {name!r}; expected one of {sorted(PUBLIC_MOBILITY_SOURCES)}") from exc


def _list_bucket_keys(bucket_url: str) -> list[str]:
    request = Request(bucket_url, headers={"User-Agent": "nam-for-dm-public-mobility/0.1"})
    with urlopen(request, timeout=60) as response:
        payload = response.read()
    root = ElementTree.fromstring(payload)
    namespace = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    keys = [element.text or "" for element in root.findall("s3:Contents/s3:Key", namespace)]
    return keys


def _download_file(url: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    request = Request(url, headers={"User-Agent": "nam-for-dm-public-mobility/0.1"})
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with urlopen(request, timeout=120) as response, tmp_path.open("wb") as handle:
        shutil.copyfileobj(response, handle)
    tmp_path.replace(path)
    print(f"downloaded: {path}")


def _collect_filtered_tlc_trips(
    paths: list[Path],
    *,
    start: pd.Timestamp,
    end: pd.Timestamp,
    min_distance_m: float,
    min_duration_s: float,
    max_duration_s: float,
    chunksize: int,
    max_rows: int,
) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    rows_seen = 0
    for chunk in _iter_tlc_parquet_chunks(paths, chunksize=chunksize):
        if max_rows > 0:
            remaining = int(max_rows) - rows_seen
            if remaining <= 0:
                break
            chunk = chunk.head(remaining)
        normalized = _normalize_tlc_chunk(chunk)
        rows_seen += len(normalized)
        valid = (
            normalized["start_datetime"].notna()
            & normalized["end_datetime"].notna()
            & (normalized["start_datetime"] >= start)
            & (normalized["start_datetime"] < end)
            & normalized["pickup_zone_id"].notna()
            & normalized["dropoff_zone_id"].notna()
            & (normalized["pickup_zone_id"] > 0)
            & (normalized["dropoff_zone_id"] > 0)
            & (normalized["distance_m"] >= float(min_distance_m))
            & (normalized["duration_s"] >= float(min_duration_s))
            & (normalized["duration_s"] <= float(max_duration_s))
        )
        if valid.any():
            parts.append(normalized.loc[valid].copy())
        if max_rows > 0 and rows_seen >= int(max_rows):
            break
    if not parts:
        return pd.DataFrame(
            columns=["start_datetime", "end_datetime", "pickup_zone_id", "dropoff_zone_id", "distance_m", "duration_s"]
        )
    return pd.concat(parts, ignore_index=True)


def _iter_tlc_parquet_chunks(paths: list[Path], *, chunksize: int):
    import pyarrow.parquet as pq

    for path in paths:
        parquet = pq.ParquetFile(path)
        schema_names = set(parquet.schema.names)
        columns = [
            column
            for column in (
                "tpep_pickup_datetime",
                "tpep_dropoff_datetime",
                "lpep_pickup_datetime",
                "lpep_dropoff_datetime",
                "pickup_datetime",
                "dropoff_datetime",
                "PULocationID",
                "DOLocationID",
                "trip_distance",
                "trip_miles",
            )
            if column in schema_names
        ]
        for batch in parquet.iter_batches(batch_size=chunksize, columns=columns):
            yield batch.to_pandas()


def _normalize_tlc_chunk(chunk: pd.DataFrame) -> pd.DataFrame:
    pickup_time = _first_existing(
        chunk,
        ("tpep_pickup_datetime", "lpep_pickup_datetime", "pickup_datetime", "start_datetime"),
    )
    dropoff_time = _first_existing(
        chunk,
        ("tpep_dropoff_datetime", "lpep_dropoff_datetime", "dropoff_datetime", "end_datetime"),
    )
    pickup_zone = _first_existing(chunk, ("PULocationID", "pickup_zone_id"))
    dropoff_zone = _first_existing(chunk, ("DOLocationID", "dropoff_zone_id"))
    out = pd.DataFrame(
        {
            "start_datetime": pd.to_datetime(chunk[pickup_time], errors="coerce"),
            "end_datetime": pd.to_datetime(chunk[dropoff_time], errors="coerce"),
            "pickup_zone_id": pd.to_numeric(chunk[pickup_zone], errors="coerce"),
            "dropoff_zone_id": pd.to_numeric(chunk[dropoff_zone], errors="coerce"),
        }
    )
    distance_col = None
    for candidate in ("trip_distance", "trip_miles"):
        if candidate in chunk.columns:
            distance_col = candidate
            break
    if distance_col is not None:
        out["distance_m"] = pd.to_numeric(chunk[distance_col], errors="coerce").fillna(0.0).astype(np.float32) * 1609.344
    else:
        out["distance_m"] = 0.0
    out["duration_s"] = (out["end_datetime"] - out["start_datetime"]).dt.total_seconds().astype(np.float32)
    return out


def _load_taxi_zone_geometries(path: Path):
    import geopandas as gpd

    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            shp_names = [name for name in archive.namelist() if name.lower().endswith(".shp")]
            if not shp_names:
                raise ValueError(f"{path} does not contain a shapefile")
            read_path = f"zip://{path}!{shp_names[0]}"
    else:
        read_path = path
    zones = gpd.read_file(read_path)
    if "LocationID" not in zones.columns:
        raise ValueError(f"{path} is missing LocationID")
    if zones.crs is None:
        zones = zones.set_crs("EPSG:2263")
    zones = zones.to_crs("EPSG:4326")
    centroids = zones.to_crs("EPSG:3857").geometry.centroid
    centroids = gpd.GeoSeries(centroids, crs="EPSG:3857").to_crs("EPSG:4326")
    out = zones[["LocationID"]].copy()
    out["lon"] = centroids.x.astype(float)
    out["lat"] = centroids.y.astype(float)
    return out


def _write_download_manifest(path: Path, files: list[dict[str, str]], local_paths: list[Path]) -> None:
    with path.open("w", newline="") as handle:
        fieldnames = ["source", "month", "url", "filename", "format", "local_path"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for item, local_path in zip(files, local_paths):
            writer.writerow({**item, "local_path": str(local_path)})


def _collect_filtered_coordinate_trips(
    paths: list[Path],
    *,
    source: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    min_distance_m: float,
    min_duration_s: float,
    max_duration_s: float,
    chunksize: int,
    max_rows: int,
) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    rows_seen = 0
    for chunk in _iter_raw_coordinate_chunks(paths, chunksize=chunksize):
        if max_rows > 0:
            remaining = int(max_rows) - rows_seen
            if remaining <= 0:
                break
            chunk = chunk.head(remaining)
        normalized = _normalize_coordinate_chunk(chunk, source=source)
        rows_seen += len(normalized)
        valid = (
            normalized["start_datetime"].notna()
            & normalized["end_datetime"].notna()
            & (normalized["start_datetime"] >= start)
            & (normalized["start_datetime"] < end)
            & normalized[["start_lon", "start_lat", "end_lon", "end_lat"]].notna().all(axis=1)
            & normalized["start_lon"].between(-180, 180)
            & normalized["end_lon"].between(-180, 180)
            & normalized["start_lat"].between(-90, 90)
            & normalized["end_lat"].between(-90, 90)
            & (normalized["distance_m"] >= float(min_distance_m))
            & (normalized["duration_s"] >= float(min_duration_s))
            & (normalized["duration_s"] <= float(max_duration_s))
        )
        if valid.any():
            parts.append(normalized.loc[valid].copy())
        if max_rows > 0 and rows_seen >= int(max_rows):
            break
    if not parts:
        return pd.DataFrame(
            columns=["start_datetime", "end_datetime", "start_lon", "start_lat", "end_lon", "end_lat", "distance_m", "duration_s"]
        )
    return pd.concat(parts, ignore_index=True)


def _iter_raw_coordinate_chunks(paths: list[Path], *, chunksize: int):
    for path in paths:
        if path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path) as archive:
                names = [
                    name
                    for name in archive.namelist()
                    if name.lower().endswith(".csv")
                    and "__macosx" not in name.lower()
                    and not Path(name).name.startswith("._")
                ]
                if not names:
                    raise ValueError(f"{path} does not contain a CSV file")
                for name in names:
                    with archive.open(name) as handle:
                        yield from pd.read_csv(
                            handle,
                            chunksize=chunksize,
                            encoding_errors="replace",
                            low_memory=False,
                        )
        else:
            yield from pd.read_csv(
                path,
                chunksize=chunksize,
                encoding_errors="replace",
                low_memory=False,
            )


def _normalize_coordinate_chunk(chunk: pd.DataFrame, *, source: str) -> pd.DataFrame:
    start_time_col = _first_existing(chunk, ("started_at", "starttime", "start_time", "start_datetime"))
    end_time_col = _first_existing(chunk, ("ended_at", "stoptime", "end_time", "end_datetime"))
    start_lon_col = _first_existing(chunk, ("start_lng", "start_lon", "start station longitude", "start_station_longitude"))
    start_lat_col = _first_existing(chunk, ("start_lat", "start station latitude", "start_station_latitude"))
    end_lon_col = _first_existing(chunk, ("end_lng", "end_lon", "end station longitude", "end_station_longitude"))
    end_lat_col = _first_existing(chunk, ("end_lat", "end station latitude", "end_station_latitude"))
    out = pd.DataFrame(
        {
            "start_datetime": pd.to_datetime(chunk[start_time_col], errors="coerce"),
            "end_datetime": pd.to_datetime(chunk[end_time_col], errors="coerce"),
            "start_lon": pd.to_numeric(chunk[start_lon_col], errors="coerce"),
            "start_lat": pd.to_numeric(chunk[start_lat_col], errors="coerce"),
            "end_lon": pd.to_numeric(chunk[end_lon_col], errors="coerce"),
            "end_lat": pd.to_numeric(chunk[end_lat_col], errors="coerce"),
        }
    )
    out["duration_s"] = (out["end_datetime"] - out["start_datetime"]).dt.total_seconds().astype(np.float32)
    out["distance_m"] = _straight_line_distance_m(out)
    out["source"] = source
    return out


def _first_existing(frame: pd.DataFrame, candidates: tuple[str, ...]) -> str:
    by_lower = {str(column).lower(): column for column in frame.columns}
    for candidate in candidates:
        if candidate.lower() in by_lower:
            return by_lower[candidate.lower()]
    raise ValueError(f"Missing one of columns {candidates}; available columns: {list(frame.columns)}")


def _straight_line_distance_m(frame: pd.DataFrame) -> np.ndarray:
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    sx, sy = transformer.transform(frame["start_lon"].to_numpy(np.float64), frame["start_lat"].to_numpy(np.float64))
    ex, ey = transformer.transform(frame["end_lon"].to_numpy(np.float64), frame["end_lat"].to_numpy(np.float64))
    return np.hypot(np.asarray(sx) - np.asarray(ex), np.asarray(sy) - np.asarray(ey)).astype(np.float32)


def _bounds_from_trips(frame: pd.DataFrame, q_low: float, q_high: float) -> tuple[float, float, float, float]:
    combined_lon = pd.concat([frame["start_lon"], frame["end_lon"]], ignore_index=True)
    combined_lat = pd.concat([frame["start_lat"], frame["end_lat"]], ignore_index=True)
    lon_min, lon_max = combined_lon.quantile([q_low, q_high])
    lat_min, lat_max = combined_lat.quantile([q_low, q_high])
    if not (lon_min < lon_max and lat_min < lat_max):
        raise ValueError("Invalid geographic bounds after quantile filtering")
    lon_pad = max(float(lon_max - lon_min) * 0.01, 1e-5)
    lat_pad = max(float(lat_max - lat_min) * 0.01, 1e-5)
    return float(lon_min - lon_pad), float(lon_max + lon_pad), float(lat_min - lat_pad), float(lat_max + lat_pad)


def _make_metric_grid_borders(
    lon_min: float,
    lon_max: float,
    lat_min: float,
    lat_max: float,
    grid_cell_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    to_metric = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    to_wgs84 = Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True)
    x_min, y_min = to_metric.transform(lon_min, lat_min)
    x_max, y_max = to_metric.transform(lon_max, lat_max)
    if x_min > x_max:
        x_min, x_max = x_max, x_min
    if y_min > y_max:
        y_min, y_max = y_max, y_min
    x_edges = _metric_edges(x_min, x_max, grid_cell_size)
    y_edges = _metric_edges(y_min, y_max, grid_cell_size)
    lon_borders = np.asarray([to_wgs84.transform(x, y_min)[0] for x in x_edges], dtype=np.float64)
    lat_borders = np.asarray([to_wgs84.transform(x_min, y)[1] for y in y_edges], dtype=np.float64)
    return lon_borders, lat_borders


def _metric_edges(v_min: float, v_max: float, step: float) -> np.ndarray:
    count = max(1, int(math.ceil((v_max - v_min) / step)))
    return v_min + np.arange(count + 1, dtype=np.float64) * step


def _materialize_coordinate_od_graph(
    frame: pd.DataFrame,
    *,
    source: str,
    city: str,
    time_bin_size: float,
    start: pd.Timestamp,
    end: pd.Timestamp,
    output_path: Path,
    lon_borders: np.ndarray,
    lat_borders: np.ndarray,
    grid_cell_size: int,
    near_trip_radius_m: float,
    near_trip_policy: str,
    force: bool,
) -> ODGraphSummary:
    rows = len(lat_borders) - 1
    cols = len(lon_borders) - 1
    cells = rows * cols
    start_col = _grid_positions(frame["start_lon"].to_numpy(np.float64), lon_borders)
    end_col = _grid_positions(frame["end_lon"].to_numpy(np.float64), lon_borders)
    start_row = _grid_positions(frame["start_lat"].to_numpy(np.float64), lat_borders)
    end_row = _grid_positions(frame["end_lat"].to_numpy(np.float64), lat_borders)
    in_grid = (
        (start_col >= 0)
        & (start_col < cols)
        & (end_col >= 0)
        & (end_col < cols)
        & (start_row >= 0)
        & (start_row < rows)
        & (end_row >= 0)
        & (end_row < rows)
    )
    if not np.any(in_grid):
        raise ValueError("No trips remain inside the quantile grid")
    part = frame.loc[in_grid].copy()
    origin_cell = (start_row[in_grid].astype(np.int64) * cols) + start_col[in_grid].astype(np.int64)
    dest_cell = (end_row[in_grid].astype(np.int64) * cols) + end_col[in_grid].astype(np.int64)
    distance_m = part["distance_m"].to_numpy(np.float32, copy=False)
    duration_s = part["duration_s"].to_numpy(np.float32, copy=False)
    near_mask = distance_m <= float(near_trip_radius_m)
    if near_trip_policy == "self_loop":
        dest_cell = dest_cell.copy()
        dest_cell[near_mask] = origin_cell[near_mask]

    step_seconds = int(round(float(time_bin_size) * 3600))
    n_bins = int(math.ceil((end - start).total_seconds() / step_seconds))
    bin_start_times = start + pd.to_timedelta(np.arange(n_bins) * step_seconds, unit="s")
    starts = (part["start_datetime"] - start).dt.total_seconds().to_numpy(np.float64)
    bin_idx = np.floor(starts / step_seconds).astype(np.int64)
    valid_bin = (bin_idx >= 0) & (bin_idx < n_bins)
    bin_idx = bin_idx[valid_bin]
    origin_cell = origin_cell[valid_bin]
    dest_cell = dest_cell[valid_bin]
    near_mask = near_mask[valid_bin]
    distance_m = distance_m[valid_bin]
    duration_s = duration_s[valid_bin]

    active_cells = np.union1d(origin_cell, dest_cell).astype(np.int32, copy=False)
    cell_to_node = np.full(cells, -1, dtype=np.int32)
    cell_to_node[active_cells] = np.arange(active_cells.size, dtype=np.int32)
    origin_node = cell_to_node[origin_cell]
    dest_node = cell_to_node[dest_cell]
    node_count = int(active_cells.size)
    pickup_counts = _dense_counts(bin_idx, origin_node, n_bins, node_count)
    dropoff_counts = _dense_counts(bin_idx, dest_node, n_bins, node_count)
    local_trip_counts = _dense_counts(bin_idx[near_mask], origin_node[near_mask], n_bins, node_count)

    edge_mask = np.ones(origin_node.shape, dtype=bool)
    if near_trip_policy == "drop":
        edge_mask &= ~near_mask
    edge_bin = bin_idx[edge_mask].astype(np.int64, copy=False)
    edge_src = origin_node[edge_mask].astype(np.int64, copy=False)
    edge_dst = dest_node[edge_mask].astype(np.int64, copy=False)
    edge_key = edge_bin * (node_count * node_count) + edge_src * node_count + edge_dst
    unique_key, inverse, edge_count = np.unique(edge_key, return_inverse=True, return_counts=True)
    edge_bin_idx = (unique_key // (node_count * node_count)).astype(np.int32)
    pair_key = unique_key % (node_count * node_count)
    edge_src_node = (pair_key // node_count).astype(np.int32)
    edge_dst_node = (pair_key % node_count).astype(np.int32)
    distance_sum = np.bincount(inverse, weights=distance_m[edge_mask], minlength=unique_key.size)
    duration_sum = np.bincount(inverse, weights=duration_s[edge_mask], minlength=unique_key.size)
    edge_count_f = edge_count.astype(np.float64)
    edge_mean_distance_m = (distance_sum / np.maximum(edge_count_f, 1.0)).astype(np.float32)
    edge_mean_duration_s = (duration_sum / np.maximum(edge_count_f, 1.0)).astype(np.float32)
    node_rows = (active_cells // cols).astype(np.int16)
    node_cols = (active_cells % cols).astype(np.int16)

    payload = {
        "city": np.asarray(city),
        "source": np.asarray(source),
        "grid_cell_size": np.asarray(grid_cell_size, dtype=np.int32),
        "time_bin_size": np.asarray(float(time_bin_size), dtype=np.float32),
        "rows": np.asarray(rows, dtype=np.int32),
        "cols": np.asarray(cols, dtype=np.int32),
        "lon_borders": lon_borders,
        "lat_borders": lat_borders,
        "bin_start_times": bin_start_times.to_numpy(dtype="datetime64[ns]"),
        "node_cell_ids": active_cells,
        "node_rows": node_rows,
        "node_cols": node_cols,
        "pickup_counts": pickup_counts,
        "dropoff_counts": dropoff_counts,
        "local_trip_counts": local_trip_counts,
        "edge_bin_idx": edge_bin_idx,
        "edge_src": edge_src_node,
        "edge_dst": edge_dst_node,
        "edge_count": edge_count.astype(np.uint32, copy=False),
        "edge_mean_distance_m": edge_mean_distance_m,
        "edge_mean_duration_s": edge_mean_duration_s,
        "near_trip_radius_m": np.asarray(float(near_trip_radius_m), dtype=np.float32),
        "near_trip_policy": np.asarray(near_trip_policy),
        "additional_time_feature_names": np.asarray(
            ["weekday", "hour", "month", "is_weekend", "hour_sin", "hour_cos", "weekday_sin", "weekday_cos"]
        ),
        "additional_time_features": additional_time_features(bin_start_times),
    }
    graph_level_features = _precompute_base_graph_level_features(payload, transform="log1p")
    payload["graph_level_features"] = graph_level_features
    payload["graph_level_feature_names"] = np.asarray(BASE_GRAPH_LEVEL_FEATURE_NAMES)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and not force:
        raise FileExistsError(f"{output_path} exists; pass --force to overwrite")
    np.savez_compressed(output_path, **payload)

    unique_pairs = np.unique(edge_src_node.astype(np.int64) * node_count + edge_dst_node.astype(np.int64))
    _used_bins, per_bin_edges = np.unique(edge_bin_idx, return_counts=True)
    avg_edges = float(per_bin_edges.mean()) if per_bin_edges.size else 0.0
    p95_edges = float(np.quantile(per_bin_edges, 0.95)) if per_bin_edges.size else 0.0
    max_edges = int(per_bin_edges.max()) if per_bin_edges.size else 0
    grid_spatial_edges = 2 * (rows * max(cols - 1, 0) + cols * max(rows - 1, 0))
    return ODGraphSummary(
        city=city,
        grid_cell_size=int(grid_cell_size),
        time_bin_size=float(time_bin_size),
        rows=rows,
        cols=cols,
        grid_cells_rect=cells,
        active_nodes=node_count,
        bins=n_bins,
        trips_after_initial_filter=int(len(frame)),
        trips_after_grid_filter=int(bin_idx.size),
        near_trip_count=int(near_mask.sum()),
        near_trip_share=float(near_mask.mean()) if near_mask.size else 0.0,
        unique_od_pairs_overall=int(unique_pairs.size),
        temporal_edge_rows=int(unique_key.size),
        nonzero_edge_bins=int(per_bin_edges.size),
        avg_edges_per_nonzero_bin=avg_edges,
        p95_edges_per_nonzero_bin=p95_edges,
        max_edges_per_bin=max_edges,
        grid_sample_nodes_t4=4 * cells,
        grid_sample_edges_t4_lag1=4 * cells + 4 * grid_spatial_edges + 3 * cells,
        od_sample_nodes_t4=4 * node_count,
        od_est_sample_edges_t4_lag1=4 * node_count + 3 * node_count + 4.0 * avg_edges,
        output_path=str(output_path),
    )


def _materialize_zone_od_graph(
    frame: pd.DataFrame,
    *,
    zones,
    source: str,
    city: str,
    time_bin_size: float,
    start: pd.Timestamp,
    end: pd.Timestamp,
    output_path: Path,
    grid_cell_size: int,
    force: bool,
) -> ODGraphSummary:
    observed_zone_ids = np.union1d(
        frame["pickup_zone_id"].to_numpy(np.int64),
        frame["dropoff_zone_id"].to_numpy(np.int64),
    )
    zone_table = zones[zones["LocationID"].astype(np.int64).isin(observed_zone_ids)].copy()
    if zone_table.empty:
        raise ValueError("No observed TLC zone IDs match the taxi-zone geometry file")
    zone_ids = zone_table["LocationID"].to_numpy(np.int32, copy=False)
    zone_to_node = {int(zone_id): idx for idx, zone_id in enumerate(zone_ids)}
    mask = frame["pickup_zone_id"].astype(int).isin(zone_to_node) & frame["dropoff_zone_id"].astype(int).isin(zone_to_node)
    frame = frame.loc[mask].copy()
    if frame.empty:
        raise ValueError("No TLC trips left after matching taxi zones")
    origin_node = frame["pickup_zone_id"].map(zone_to_node).to_numpy(np.int64)
    dest_node = frame["dropoff_zone_id"].map(zone_to_node).to_numpy(np.int64)
    node_count = int(zone_ids.size)

    lon = zone_table["lon"].to_numpy(np.float64)
    lat = zone_table["lat"].to_numpy(np.float64)
    lon_pad = max(float(lon.max() - lon.min()) * 0.01, 1e-5)
    lat_pad = max(float(lat.max() - lat.min()) * 0.01, 1e-5)
    lon_borders, lat_borders = _make_metric_grid_borders(
        float(lon.min() - lon_pad),
        float(lon.max() + lon_pad),
        float(lat.min() - lat_pad),
        float(lat.max() + lat_pad),
        grid_cell_size,
    )
    rows = len(lat_borders) - 1
    cols = len(lon_borders) - 1
    node_cols = _grid_positions(lon, lon_borders).astype(np.int16, copy=False)
    node_rows = _grid_positions(lat, lat_borders).astype(np.int16, copy=False)

    step_seconds = int(round(float(time_bin_size) * 3600))
    n_bins = int(math.ceil((end - start).total_seconds() / step_seconds))
    bin_start_times = start + pd.to_timedelta(np.arange(n_bins) * step_seconds, unit="s")
    starts = (frame["start_datetime"] - start).dt.total_seconds().to_numpy(np.float64)
    bin_idx = np.floor(starts / step_seconds).astype(np.int64)
    valid_bin = (bin_idx >= 0) & (bin_idx < n_bins)
    bin_idx = bin_idx[valid_bin]
    origin_node = origin_node[valid_bin]
    dest_node = dest_node[valid_bin]
    distance_m = frame["distance_m"].to_numpy(np.float32, copy=False)[valid_bin]
    duration_s = frame["duration_s"].to_numpy(np.float32, copy=False)[valid_bin]
    local_mask = origin_node == dest_node
    pickup_counts = _dense_counts(bin_idx, origin_node, n_bins, node_count)
    dropoff_counts = _dense_counts(bin_idx, dest_node, n_bins, node_count)
    local_trip_counts = _dense_counts(bin_idx[local_mask], origin_node[local_mask], n_bins, node_count)

    edge_key = bin_idx * (node_count * node_count) + origin_node * node_count + dest_node
    unique_key, inverse, edge_count = np.unique(edge_key, return_inverse=True, return_counts=True)
    edge_bin_idx = (unique_key // (node_count * node_count)).astype(np.int32)
    pair_key = unique_key % (node_count * node_count)
    edge_src_node = (pair_key // node_count).astype(np.int32)
    edge_dst_node = (pair_key % node_count).astype(np.int32)
    distance_sum = np.bincount(inverse, weights=distance_m, minlength=unique_key.size)
    duration_sum = np.bincount(inverse, weights=duration_s, minlength=unique_key.size)
    edge_count_f = edge_count.astype(np.float64)
    edge_mean_distance_m = (distance_sum / np.maximum(edge_count_f, 1.0)).astype(np.float32)
    edge_mean_duration_s = (duration_sum / np.maximum(edge_count_f, 1.0)).astype(np.float32)

    payload = {
        "city": np.asarray(city),
        "source": np.asarray(source),
        "grid_cell_size": np.asarray(grid_cell_size, dtype=np.int32),
        "time_bin_size": np.asarray(float(time_bin_size), dtype=np.float32),
        "rows": np.asarray(rows, dtype=np.int32),
        "cols": np.asarray(cols, dtype=np.int32),
        "lon_borders": lon_borders,
        "lat_borders": lat_borders,
        "bin_start_times": bin_start_times.to_numpy(dtype="datetime64[ns]"),
        "node_cell_ids": zone_ids,
        "node_zone_ids": zone_ids,
        "node_rows": node_rows,
        "node_cols": node_cols,
        "node_lons": lon.astype(np.float32),
        "node_lats": lat.astype(np.float32),
        "pickup_counts": pickup_counts,
        "dropoff_counts": dropoff_counts,
        "local_trip_counts": local_trip_counts,
        "edge_bin_idx": edge_bin_idx,
        "edge_src": edge_src_node,
        "edge_dst": edge_dst_node,
        "edge_count": edge_count.astype(np.uint32, copy=False),
        "edge_mean_distance_m": edge_mean_distance_m,
        "edge_mean_duration_s": edge_mean_duration_s,
        "near_trip_radius_m": np.asarray(0.0, dtype=np.float32),
        "near_trip_policy": np.asarray("zone_self_loop"),
        "additional_time_feature_names": np.asarray(
            ["weekday", "hour", "month", "is_weekend", "hour_sin", "hour_cos", "weekday_sin", "weekday_cos"]
        ),
        "additional_time_features": additional_time_features(bin_start_times),
    }
    graph_level_features = _precompute_base_graph_level_features(payload, transform="log1p")
    payload["graph_level_features"] = graph_level_features
    payload["graph_level_feature_names"] = np.asarray(BASE_GRAPH_LEVEL_FEATURE_NAMES)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and not force:
        raise FileExistsError(f"{output_path} exists; pass --force to overwrite")
    np.savez_compressed(output_path, **payload)

    unique_pairs = np.unique(edge_src_node.astype(np.int64) * node_count + edge_dst_node.astype(np.int64))
    _used_bins, per_bin_edges = np.unique(edge_bin_idx, return_counts=True)
    avg_edges = float(per_bin_edges.mean()) if per_bin_edges.size else 0.0
    p95_edges = float(np.quantile(per_bin_edges, 0.95)) if per_bin_edges.size else 0.0
    max_edges = int(per_bin_edges.max()) if per_bin_edges.size else 0
    cells = rows * cols
    grid_spatial_edges = 2 * (rows * max(cols - 1, 0) + cols * max(rows - 1, 0))
    return ODGraphSummary(
        city=city,
        grid_cell_size=int(grid_cell_size),
        time_bin_size=float(time_bin_size),
        rows=rows,
        cols=cols,
        grid_cells_rect=cells,
        active_nodes=node_count,
        bins=n_bins,
        trips_after_initial_filter=int(len(frame)),
        trips_after_grid_filter=int(bin_idx.size),
        near_trip_count=int(local_mask.sum()),
        near_trip_share=float(local_mask.mean()) if local_mask.size else 0.0,
        unique_od_pairs_overall=int(unique_pairs.size),
        temporal_edge_rows=int(unique_key.size),
        nonzero_edge_bins=int(per_bin_edges.size),
        avg_edges_per_nonzero_bin=avg_edges,
        p95_edges_per_nonzero_bin=p95_edges,
        max_edges_per_bin=max_edges,
        grid_sample_nodes_t4=4 * cells,
        grid_sample_edges_t4_lag1=4 * cells + 4 * grid_spatial_edges + 3 * cells,
        od_sample_nodes_t4=4 * node_count,
        od_est_sample_edges_t4_lag1=4 * node_count + 3 * node_count + 4.0 * avg_edges,
        output_path=str(output_path),
    )


def _dense_counts(bin_idx: np.ndarray, node_idx: np.ndarray, bins: int, node_count: int) -> np.ndarray:
    if bin_idx.size == 0:
        return np.zeros((bins, node_count), dtype=np.float32)
    keys = bin_idx.astype(np.int64) * node_count + node_idx.astype(np.int64)
    return np.bincount(keys, minlength=bins * node_count).reshape(bins, node_count).astype(np.float32)


def _grid_positions(values: np.ndarray, borders: np.ndarray) -> np.ndarray:
    positions = np.searchsorted(borders, values, side="right") - 1
    positions = positions.astype(np.int64, copy=False)
    positions[np.isclose(values, borders[-1])] = len(borders) - 2
    return positions
