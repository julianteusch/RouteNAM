from __future__ import annotations

from pathlib import Path

from routenam.paths import format_path_token, get_data_dir


def temporal_od_graph_stem(city: str, grid_cell_size, time_bin_size) -> str:
    return (
        f"{city}_gcs_{format_path_token(grid_cell_size)}_"
        f"tbs_{format_path_token(time_bin_size)}_odgraph"
    )


def temporal_od_graph_candidates(
    data_dir: Path,
    city: str,
    grid_cell_size,
    time_bin_size,
) -> list[Path]:
    stem = temporal_od_graph_stem(city, grid_cell_size, time_bin_size)
    return [
        data_dir / f"{stem}_context_spatial.npz",
        data_dir / f"{stem}_spatial.npz",
        data_dir / f"{stem}_context.npz",
        data_dir / f"{stem}.npz",
    ]


def find_temporal_od_graph_artifact(
    data_dir: Path,
    city: str,
    grid_cell_size,
    time_bin_size,
    *,
    require_exists: bool = False,
) -> Path:
    candidates = temporal_od_graph_candidates(Path(data_dir), city, grid_cell_size, time_bin_size)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    if require_exists:
        names = ", ".join(str(path) for path in candidates)
        raise FileNotFoundError(f"No temporal OD graph artifact found. Tried: {names}")
    return candidates[-1]


def find_data_file(config) -> Path:
    data_dir = get_data_dir(config)
    prefix = (
        f"{config.city}_gcs_{format_path_token(config.grid_cell_size)}_"
        f"tbs_{format_path_token(config.time_bin_size)}"
    )
    for path in sorted(data_dir.iterdir()):
        if path.name.startswith(prefix):
            return path
    raise FileNotFoundError(f"No data file matching {prefix!r} in {data_dir}")
