#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from routenam.data.public_mobility import (  # noqa: E402
    PUBLIC_MOBILITY_SOURCES,
    download_monthly_files,
    list_monthly_files,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download public mobility source files with safe dry-run support.")
    parser.add_argument("--source", choices=sorted(PUBLIC_MOBILITY_SOURCES), default=None)
    parser.add_argument("--months", nargs="+", default=None, help="Months as YYYYMM or YYYY-MM.")
    parser.add_argument("--output_dir", type=Path, default=PROJECT_ROOT / "data" / "public_mobility" / "raw")
    parser.add_argument("--dry_run", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--force", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--list_sources", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.list_sources:
        for name, spec in PUBLIC_MOBILITY_SOURCES.items():
            print(f"{name}: {spec.source_url} ({spec.trip_format})")
        return 0
    if args.source is None or not args.months:
        raise SystemExit("--source and --months are required unless --list_sources is used")
    if args.dry_run:
        for item in list_monthly_files(args.source, args.months):
            print(f"{item['source']} {item['month']}: {item['url']}")
        print("Dry run only. Pass --no-dry_run to download.")
        return 0
    download_monthly_files(args.source, args.months, args.output_dir / args.source, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
