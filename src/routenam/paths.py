from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"


def format_path_token(value) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def get_data_dir(config=None) -> Path:
    return Path(getattr(config, "data_dir", DEFAULT_DATA_DIR))


def get_results_dir(config=None) -> Path:
    return Path(getattr(config, "results_dir", DEFAULT_RESULTS_DIR))
