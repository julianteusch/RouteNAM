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

from routenam.data.contextual_sensor_networks import (  # noqa: E402
    CONTEXTUAL_SENSOR_SOURCES,
    build_contextual_sensor_graph,
    download_contextual_sensor_source,
    expected_contextual_sensor_path,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build ST-GraphBEAM sensor graph artifacts from contextual public datasets.")
    parser.add_argument("--sources", nargs="+", default=sorted(CONTEXTUAL_SENSOR_SOURCES))
    parser.add_argument("--raw_dir", type=Path, default=PROJECT_ROOT / "data" / "contextual_sensor_networks" / "raw")
    parser.add_argument("--output_dir", type=Path, default=PROJECT_ROOT / "data" / "contextual_sensor_networks" / "sensor_graphs")
    parser.add_argument("--summary_csv", type=Path, default=None)
    parser.add_argument("--download", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    parser.add_argument("--max_nodes", type=int, default=None)
    parser.add_argument("--top_k", type=int, default=None)
    parser.add_argument("--force", action=argparse.BooleanOptionalAction, default=False)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary_csv = args.summary_csv or args.output_dir / "contextual_sensor_graph_summary.csv"
    for source in args.sources:
        if source not in CONTEXTUAL_SENSOR_SOURCES:
            raise ValueError(f"Unknown source {source!r}; expected {sorted(CONTEXTUAL_SENSOR_SOURCES)}")
        if args.download:
            raw_path = download_contextual_sensor_source(source, args.raw_dir, force=False)
        else:
            raw_path = expected_contextual_sensor_path(source, args.raw_dir)
            if not raw_path.exists():
                raise FileNotFoundError(f"Missing raw file {raw_path}; re-run with --download")
        start = pd.Timestamp(args.start) if args.start else None
        end = pd.Timestamp(args.end) if args.end else None
        output_path = args.output_dir / f"{source}_practical_sensor_graph.npz"
        summary = build_contextual_sensor_graph(
            source=source,
            raw_path=raw_path,
            output_path=output_path,
            start=start,
            end=end,
            max_nodes=args.max_nodes,
            top_k=args.top_k,
            force=bool(args.force),
        )
        _upsert_summary(summary_csv, summary.as_dict())
        print(
            f"Wrote {output_path}; category={summary.category}; nodes={summary.nodes:,}; bins={summary.bins:,}; "
            f"edges={summary.directed_edges:,}; missing={summary.missing_share:.4f}",
            flush=True,
        )
    return 0


def _upsert_summary(path: Path, row: dict[str, object]) -> None:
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
