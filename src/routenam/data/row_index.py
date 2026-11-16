from __future__ import annotations

from pathlib import Path

import numpy as np


ROW_INDEX_SUFFIX = "_row_index.npz"


def row_index_path(matrix_path: str | Path) -> Path:
    path = Path(matrix_path)
    return path.with_name(f"{path.stem}{ROW_INDEX_SUFFIX}")


def save_row_indices(matrix_path: str | Path, row_indices: np.ndarray | list[int]) -> Path:
    indices = np.asarray(row_indices, dtype=np.int64)
    if indices.ndim != 1:
        raise ValueError(f"Expected one-dimensional row indices, got {indices.shape}")
    output_path = row_index_path(matrix_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, row_indices=indices)
    return output_path


def load_row_indices(matrix_path: str | Path, expected_len: int | None = None) -> np.ndarray | None:
    path = row_index_path(matrix_path)
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as data:
        row_indices = np.asarray(data["row_indices"], dtype=np.int64)
    if row_indices.ndim != 1:
        raise ValueError(f"Expected one-dimensional row indices in {path}, got {row_indices.shape}")
    if expected_len is not None and row_indices.shape[0] != expected_len:
        raise ValueError(
            f"Row-index sidecar length mismatch for {Path(matrix_path).name}: "
            f"expected {expected_len}, got {row_indices.shape[0]}"
        )
    return row_indices
