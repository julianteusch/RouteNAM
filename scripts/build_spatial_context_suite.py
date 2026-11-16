#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from routenam.data.gtfs_feeds import gtfs_paths_for_city, infer_city_from_graph_data  # noqa: E402


DEFAULT_GROUPS = {
    "public_q1": PROJECT_ROOT / "data" / "public_mobility" / "temporal_od_graphs" / "*202401_202403*_context.npz",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build OSM/GTFS spatial context for graph artifacts.")
    parser.add_argument("--groups", nargs="+", default=["public_q1"])
    parser.add_argument("--paths", nargs="*", type=Path, default=[])
    parser.add_argument("--force", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--include_osm", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include_gtfs", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--auto_gtfs", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gtfs_raw_dir", type=Path, default=PROJECT_ROOT / "data" / "gtfs" / "raw")
    parser.add_argument("--allow_partial", action=argparse.BooleanOptionalAction, default=False, help="Write an artifact even if OSM or GTFS fails (off: fail loudly).")
    parser.add_argument("--merge_graph_context", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--update_existing_spatial", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--update_only_gtfs", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--point_buffer_m", type=float, default=500.0)
    parser.add_argument("--network_type", default="all", choices=["all", "all_public", "bike", "drive", "walk"])
    parser.add_argument("--dry_run", action=argparse.BooleanOptionalAction, default=False)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    paths = list(args.paths)
    for group in args.groups:
        if group not in DEFAULT_GROUPS:
            raise ValueError(f"Unknown group {group!r}; expected {sorted(DEFAULT_GROUPS)}")
        paths.extend(sorted(DEFAULT_GROUPS[group].parent.glob(DEFAULT_GROUPS[group].name)))
    paths = _dedupe_context_inputs(paths)
    for path in paths:
        output_path = path.with_name(path.stem + "_spatial.npz")
        input_path = output_path if args.update_existing_spatial and args.update_only_gtfs and output_path.exists() else path
        if output_path.exists() and not args.force:
            print(f"skip existing: {output_path}", flush=True)
            continue
        gtfs_paths = _gtfs_paths_for_graph(input_path, args.gtfs_raw_dir) if args.include_gtfs and args.auto_gtfs else ()
        if args.include_gtfs and args.auto_gtfs and not gtfs_paths:
            print(f"no local GTFS feed found for {input_path}; city={_infer_city(input_path) or 'unknown'}", flush=True)
            if args.update_only_gtfs:
                continue
        cmd = [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "augment_graph_spatial_context.py"),
            "--input_path",
            str(input_path),
            "--output_path",
            str(output_path),
            "--point_buffer_m",
            str(float(args.point_buffer_m)),
            "--network_type",
            args.network_type,
        ]
        cmd.append("--include_osm" if args.include_osm else "--no-include_osm")
        cmd.append("--include_gtfs" if args.include_gtfs else "--no-include_gtfs")
        cmd.append("--allow_partial" if args.allow_partial else "--no-allow_partial")
        cmd.append("--merge_graph_context" if args.merge_graph_context else "--no-merge_graph_context")
        cmd.append("--update_existing_spatial" if args.update_existing_spatial else "--no-update_existing_spatial")
        if args.update_only_gtfs:
            cmd.append("--update_only_gtfs")
        if args.force:
            cmd.append("--force")
        if gtfs_paths:
            cmd.append("--gtfs_path")
            cmd.extend(str(gtfs_path) for gtfs_path in gtfs_paths)
        print("+ " + " ".join(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)
    return 0


def _dedupe_context_inputs(paths: list[Path]) -> list[Path]:
    deduped: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        path = path.resolve()
        if not path.exists() or path in seen or path.name.endswith("_spatial.npz"):
            continue
        seen.add(path)
        deduped.append(path)
    return deduped


def _gtfs_paths_for_graph(path: Path, gtfs_raw_dir: Path) -> tuple[Path, ...]:
    city = _infer_city(path)
    if city is None:
        return ()
    return gtfs_paths_for_city(city, gtfs_raw_dir)


def _infer_city(path: Path) -> str | None:
    with np.load(path, allow_pickle=True) as loaded:
        data = {name: loaded[name] for name in loaded.files if name == "city"}
    return infer_city_from_graph_data(data, path)


if __name__ == "__main__":
    raise SystemExit(main())
