#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from routenam.data.contextual_sensor_networks import (  # noqa: E402
    CONTEXTUAL_SENSOR_SOURCES,
    download_contextual_sensor_source,
    write_contextual_sensor_manifest,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch public contextual sensor/time-series network datasets.")
    parser.add_argument("--sources", nargs="+", default=sorted(CONTEXTUAL_SENSOR_SOURCES))
    parser.add_argument("--raw_dir", type=Path, default=PROJECT_ROOT / "data" / "contextual_sensor_networks" / "raw")
    parser.add_argument("--force", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--dry_run", action=argparse.BooleanOptionalAction, default=False)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = []
    for source in args.sources:
        if source not in CONTEXTUAL_SENSOR_SOURCES:
            raise ValueError(f"Unknown source {source!r}; expected {sorted(CONTEXTUAL_SENSOR_SOURCES)}")
        spec = CONTEXTUAL_SENSOR_SOURCES[source]
        path = args.raw_dir / source / spec.filename
        print(f"{source}: {spec.url} -> {path}", flush=True)
        if not args.dry_run:
            path = download_contextual_sensor_source(source, args.raw_dir, force=bool(args.force))
        rows.append(
            {
                "source": source,
                "category": spec.category,
                "url": spec.url,
                "local_path": str(path),
                "source_url": spec.source_url,
            }
        )
    if not args.dry_run:
        write_contextual_sensor_manifest(args.raw_dir / "contextual_sensor_downloads.csv", rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
