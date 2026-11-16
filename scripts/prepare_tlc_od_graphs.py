#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from routenam.data.public_mobility import (  # noqa: E402
    PUBLIC_MOBILITY_SOURCES,
    build_tlc_zone_od_graph,
    download_monthly_files,
    download_tlc_taxi_zones,
    list_monthly_files,
)
from routenam.paths import format_path_token  # noqa: E402


def parse_args() -> argparse.Namespace:
    tlc_sources = [
        name for name, spec in PUBLIC_MOBILITY_SOURCES.items() if spec.trip_format == "taxi_zone_parquet"
    ]
    parser = argparse.ArgumentParser(description="Build OD graph artifacts from NYC TLC taxi-zone trip records.")
    parser.add_argument("--source", choices=sorted(tlc_sources), default="nyc_tlc_yellow")
    parser.add_argument("--months", nargs="+", required=True, help="Months as YYYYMM or YYYY-MM.")
    parser.add_argument("--raw_dir", type=Path, default=PROJECT_ROOT / "data" / "public_mobility" / "raw")
    parser.add_argument("--output_dir", type=Path, default=PROJECT_ROOT / "data" / "public_mobility" / "temporal_od_graphs")
    parser.add_argument("--summary_csv", type=Path, default=None)
    parser.add_argument("--download", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--taxi_zones_path", type=Path, default=None)
    parser.add_argument("--download_taxi_zones", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--start", default=None, help="Inclusive start timestamp. Defaults to first requested month.")
    parser.add_argument("--end", default=None, help="Exclusive end timestamp. Defaults to month after last requested month.")
    parser.add_argument("--time_bin_size", type=float, default=1.0)
    parser.add_argument("--grid_cell_size", type=int, default=1000)
    parser.add_argument("--min_distance_m", type=float, default=0.0)
    parser.add_argument("--min_duration_s", type=float, default=30.0)
    parser.add_argument("--max_duration_s", type=float, default=4 * 60 * 60)
    parser.add_argument("--chunksize", type=int, default=250_000)
    parser.add_argument("--max_rows", type=int, default=100_000)
    parser.add_argument("--force", action=argparse.BooleanOptionalAction, default=False)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    months = [_normalize_month(month) for month in args.months]
    source_raw_dir = args.raw_dir / args.source
    if args.download:
        trip_paths = download_monthly_files(args.source, months, source_raw_dir, force=args.force)
    else:
        trip_paths = [source_raw_dir / item["filename"] for item in list_monthly_files(args.source, months)]
        missing = [path for path in trip_paths if not path.exists()]
        if missing:
            raise FileNotFoundError(
                "Missing TLC raw files. Re-run with --download or fetch first:\n" + "\n".join(str(path) for path in missing)
            )
    taxi_zones_path = args.taxi_zones_path
    if taxi_zones_path is None:
        taxi_zones_path = args.raw_dir / "nyc_tlc_zones" / "taxi_zones.zip"
        if args.download_taxi_zones:
            taxi_zones_path = download_tlc_taxi_zones(taxi_zones_path.parent, force=args.force)
    if not taxi_zones_path.exists():
        raise FileNotFoundError(f"Missing taxi zone geometry: {taxi_zones_path}")

    start = pd.Timestamp(args.start) if args.start else pd.Timestamp(months[0] + "01")
    end = pd.Timestamp(args.end) if args.end else pd.Timestamp(months[-1] + "01") + pd.offsets.MonthBegin(1)
    month_token = f"{months[0]}_{months[-1]}" if months[0] != months[-1] else months[0]
    output_path = args.output_dir / (
        f"NewYork_{args.source}_{month_token}_gcs_{args.grid_cell_size}_"
        f"tbs_{format_path_token(args.time_bin_size)}_odgraph.npz"
    )
    summary = build_tlc_zone_od_graph(
        source=args.source,
        trip_paths=trip_paths,
        taxi_zones_path=taxi_zones_path,
        output_path=output_path,
        start=start,
        end=end,
        time_bin_size=float(args.time_bin_size),
        grid_cell_size=int(args.grid_cell_size),
        min_distance_m=float(args.min_distance_m),
        min_duration_s=float(args.min_duration_s),
        max_duration_s=float(args.max_duration_s),
        chunksize=int(args.chunksize),
        max_rows=int(args.max_rows),
        force=bool(args.force),
    )
    summary_csv = args.summary_csv or args.output_dir / "public_mobility_od_graph_summary.csv"
    _append_summary(summary_csv, summary.as_dict())
    print(
        f"Wrote {output_path}; nodes={summary.active_nodes:,}; bins={summary.bins:,}; "
        f"edges={summary.temporal_edge_rows:,}; trips={summary.trips_after_grid_filter:,}",
        flush=True,
    )
    return 0


def _normalize_month(month: str) -> str:
    text = str(month).replace("-", "")
    if len(text) != 6 or not text.isdigit():
        raise ValueError(f"Expected YYYYMM or YYYY-MM, got {month!r}")
    return text


def _append_summary(path: Path, row: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str]] = []
    fieldnames = list(row)
    row_key = str(row.get("output_path", ""))
    if path.exists():
        with path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = list(reader.fieldnames or [])
            rows = [existing for existing in reader if existing.get("output_path", "") != row_key]
        fieldnames = fieldnames + [key for key in row if key not in fieldnames]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
        writer.writerow(row)


if __name__ == "__main__":
    raise SystemExit(main())
