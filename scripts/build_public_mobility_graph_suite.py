#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from routenam.data.public_mobility import PUBLIC_MOBILITY_SOURCES, parse_months  # noqa: E402
from routenam.paths import format_path_token  # noqa: E402


COORDINATE_SOURCES = ("divvy", "citibike", "citibike_jc", "capital_bikeshare")
TLC_SOURCES = ("nyc_tlc_yellow", "nyc_tlc_fhvhv")

PROFILE_MAX_ROWS: dict[str, dict[str, int]] = {
    "compact": {
        "divvy": 100_000,
        "citibike": 100_000,
        "citibike_jc": 0,
        "capital_bikeshare": 0,
        "nyc_tlc_yellow": 100_000,
        "nyc_tlc_fhvhv": 100_000,
    },
    "practical": {
        "divvy": 0,
        "citibike": 0,
        "citibike_jc": 0,
        "capital_bikeshare": 0,
        "nyc_tlc_yellow": 0,
        "nyc_tlc_fhvhv": 0,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build the public mobility OD graph suite with consistent settings, "
            "including graph-level context copies."
        )
    )
    parser.add_argument("--months", nargs="+", default=["2024-01"], help="Months as YYYYMM or YYYY-MM.")
    parser.add_argument("--profile", choices=sorted(PROFILE_MAX_ROWS), default="practical")
    parser.add_argument("--sources", nargs="+", default=[*COORDINATE_SOURCES, *TLC_SOURCES])
    parser.add_argument("--raw_dir", type=Path, default=PROJECT_ROOT / "data" / "public_mobility" / "raw")
    parser.add_argument("--output_dir", type=Path, default=PROJECT_ROOT / "data" / "public_mobility" / "temporal_od_graphs")
    parser.add_argument("--summary_csv", type=Path, default=None)
    parser.add_argument("--time_bin_size", type=float, default=1.0)
    parser.add_argument("--grid_cell_size", type=int, default=1000)
    parser.add_argument("--chunksize", type=int, default=250_000)
    parser.add_argument("--download", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--force", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--augment_context", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include_weather", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry_run", action=argparse.BooleanOptionalAction, default=False)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    months = parse_months(args.months)
    summary_csv = args.summary_csv or args.output_dir / "public_mobility_od_graph_summary.csv"
    sources = _normalize_sources(args.sources)

    for source in sources:
        graph_path = _expected_graph_path(
            source=source,
            months=months,
            output_dir=args.output_dir,
            grid_cell_size=int(args.grid_cell_size),
            time_bin_size=float(args.time_bin_size),
        )
        build_cmd = _build_command(
            source=source,
            months=months,
            raw_dir=args.raw_dir,
            output_dir=args.output_dir,
            summary_csv=summary_csv,
            time_bin_size=float(args.time_bin_size),
            grid_cell_size=int(args.grid_cell_size),
            chunksize=int(args.chunksize),
            max_rows=PROFILE_MAX_ROWS[args.profile][source],
            download=bool(args.download),
            force=bool(args.force),
        )
        _run(build_cmd, dry_run=bool(args.dry_run))
        if args.augment_context:
            context_cmd = [
                sys.executable,
                str(PROJECT_ROOT / "scripts" / "augment_od_graph_context_features.py"),
                "--input_path",
                str(graph_path),
                "--output_path",
                str(graph_path.with_name(graph_path.stem + "_context.npz")),
            ]
            if args.force:
                context_cmd.append("--force")
            if not args.include_weather:
                context_cmd.append("--no-include_weather")
            _run(context_cmd, dry_run=bool(args.dry_run))
    return 0


def _normalize_sources(sources: list[str]) -> list[str]:
    normalized: list[str] = []
    for source in sources:
        if source == "all":
            normalized.extend([*COORDINATE_SOURCES, *TLC_SOURCES])
            continue
        if source not in PUBLIC_MOBILITY_SOURCES:
            raise ValueError(f"Unknown source {source!r}; expected one of {sorted(PUBLIC_MOBILITY_SOURCES)} or 'all'")
        normalized.append(source)
    deduped: list[str] = []
    for source in normalized:
        if source not in deduped:
            deduped.append(source)
    return deduped


def _expected_graph_path(
    *,
    source: str,
    months: list[str],
    output_dir: Path,
    grid_cell_size: int,
    time_bin_size: float,
) -> Path:
    month_token = f"{months[0]}_{months[-1]}" if months[0] != months[-1] else months[0]
    city = PUBLIC_MOBILITY_SOURCES[source].city
    return output_dir / (
        f"{city}_{source}_{month_token}_gcs_{grid_cell_size}_"
        f"tbs_{format_path_token(time_bin_size)}_odgraph.npz"
    )


def _build_command(
    *,
    source: str,
    months: list[str],
    raw_dir: Path,
    output_dir: Path,
    summary_csv: Path,
    time_bin_size: float,
    grid_cell_size: int,
    chunksize: int,
    max_rows: int,
    download: bool,
    force: bool,
) -> list[str]:
    script = "prepare_public_mobility_od_graphs.py" if source in COORDINATE_SOURCES else "prepare_tlc_od_graphs.py"
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / script),
        "--source",
        source,
        "--months",
        *months,
        "--raw_dir",
        str(raw_dir),
        "--output_dir",
        str(output_dir),
        "--summary_csv",
        str(summary_csv),
        "--time_bin_size",
        str(time_bin_size),
        "--grid_cell_size",
        str(grid_cell_size),
        "--chunksize",
        str(chunksize),
        "--max_rows",
        str(max_rows),
    ]
    cmd.append("--download" if download else "--no-download")
    if force:
        cmd.append("--force")
    return cmd


def _run(cmd: list[str], *, dry_run: bool) -> None:
    print("+ " + " ".join(cmd), flush=True)
    if dry_run:
        return
    subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)


if __name__ == "__main__":
    raise SystemExit(main())
