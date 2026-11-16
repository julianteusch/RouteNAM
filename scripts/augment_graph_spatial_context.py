#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from routenam.data.spatial_context import (  # noqa: E402
    SpatialContextResult,
    build_spatial_context_for_graph_data,
    merge_spatial_context_into_data,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Append OSM and optional GTFS POI/road-density node context to OD or sensor graph .npz artifacts."
    )
    parser.add_argument("--input_path", type=Path, required=True)
    parser.add_argument("--output_path", type=Path, default=None)
    parser.add_argument("--gtfs_path", type=Path, nargs="*", default=None)
    parser.add_argument("--force", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--include_osm", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include_gtfs", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--merge_node_context", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--merge_graph_context", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--update_existing_spatial", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--reuse_existing_spatial",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Reuse spatial_context_features already present in the input and only refresh merged/static graph context.",
    )
    parser.add_argument(
        "--update_only_gtfs",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Only replace GTFS spatial columns in an existing spatial artifact; useful after OSM has already been built.",
    )
    parser.add_argument("--allow_partial", action=argparse.BooleanOptionalAction, default=False, help="Write an artifact even if OSM or GTFS fails (off: fail loudly).")
    parser.add_argument("--point_buffer_m", type=float, default=500.0)
    parser.add_argument("--network_type", default="all", choices=["all", "all_public", "bike", "drive", "walk"])
    parser.add_argument("--cache_dir", type=Path, default=PROJECT_ROOT / "data" / "osm_cache")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_path = args.output_path or args.input_path.with_name(args.input_path.stem + "_spatial.npz")
    if output_path.exists() and not args.force:
        raise FileExistsError(f"{output_path} exists; pass --force to overwrite")
    _configure_osmnx_cache(args.cache_dir)
    with np.load(args.input_path, allow_pickle=True) as loaded:
        data = {name: loaded[name] for name in loaded.files}
    if args.reuse_existing_spatial:
        if "spatial_context_features" not in data or "spatial_context_feature_names" not in data:
            raise ValueError("--reuse_existing_spatial requires spatial_context_features in the input artifact")
        result = SpatialContextResult(
            features=np.asarray(data["spatial_context_features"], dtype=np.float32),
            feature_names=tuple(str(name) for name in np.asarray(data["spatial_context_feature_names"])),
            node_area_km2=np.asarray(data.get("spatial_context_node_area_km2", np.ones(data["spatial_context_features"].shape[0])), dtype=np.float32),
            source="reuse_existing_spatial",
        )
    else:
        result = build_spatial_context_for_graph_data(
            data,
            gtfs_paths=args.gtfs_path,
            include_osm=bool(args.include_osm),
            include_gtfs=bool(args.include_gtfs),
            point_buffer_m=float(args.point_buffer_m),
            network_type=args.network_type,
            allow_partial=bool(args.allow_partial),
        )
    update_feature_names = tuple(name for name in result.feature_names if name.startswith("gtfs_")) if args.update_only_gtfs else None
    data = merge_spatial_context_into_data(
        data,
        result,
        merge_node_context=bool(args.merge_node_context),
        merge_graph_context=bool(args.merge_graph_context),
        replace_existing=bool(args.update_existing_spatial),
        update_feature_names=update_feature_names,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(output_path.name + ".tmp")
    with tmp_path.open("wb") as handle:
        np.savez_compressed(handle, **data)
    tmp_path.replace(output_path)
    print(
        f"Wrote {output_path}; spatial_context_features={result.features.shape}; "
        f"node_context_features={data.get('node_context_features', np.empty((0, 0))).shape}; "
        f"graph_level_features={data.get('graph_level_features', np.empty((0, 0))).shape}; "
        f"source={result.source}",
        flush=True,
    )
    return 0


def _configure_osmnx_cache(cache_dir: Path) -> None:
    try:
        import osmnx as ox
    except Exception:
        return
    cache_dir.mkdir(parents=True, exist_ok=True)
    ox.settings.use_cache = True
    ox.settings.cache_folder = str(cache_dir)
    ox.settings.requests_timeout = 180


if __name__ == "__main__":
    raise SystemExit(main())
