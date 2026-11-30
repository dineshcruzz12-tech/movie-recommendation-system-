"""Module 1 - Data Loading: read the MovieLens CSV files."""
from pathlib import Path
from typing import Optional

import pandas as pd

from . import config


def _read(name: str, data_dir: Optional[Path]) -> pd.DataFrame:
    folder = Path(data_dir) if data_dir else config.DATA_DIR
    path = folder / name
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find {path}.\n"
            "Download the MovieLens dataset first by running:\n"
            "    python scripts/download_data.py"
        )
    return pd.read_csv(path)


def load_movies(data_dir: Optional[Path] = None) -> pd.DataFrame:
    """Columns: movieId, title, genres"""
    return _read("movies.csv", data_dir)


def load_ratings(data_dir: Optional[Path] = None) -> pd.DataFrame:
    """Columns: userId, movieId, rating, timestamp"""
    return _read("ratings.csv", data_dir)


def load_tags(data_dir: Optional[Path] = None) -> pd.DataFrame:
    """Columns: userId, movieId, tag, timestamp (tags are optional)."""
    folder = Path(data_dir) if data_dir else config.DATA_DIR
    if not (folder / "tags.csv").exists():
        return pd.DataFrame(columns=["userId", "movieId", "tag", "timestamp"])
    return _read("tags.csv", data_dir)
