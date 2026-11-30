"""Download and unzip the MovieLens 'latest-small' dataset into ./data/

Usage:  python scripts/download_data.py
"""
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from recommender import config  # noqa: E402


def main() -> None:
    target = ROOT / "data"
    target.mkdir(exist_ok=True)
    if (target / "ml-latest-small" / "ratings.csv").exists():
        print("Dataset already present in data/ml-latest-small - nothing to do.")
        return
    print(f"Downloading {config.MOVIELENS_URL} ...")
    try:
        with urllib.request.urlopen(config.MOVIELENS_URL, timeout=60) as resp:
            payload = resp.read()
    except Exception as exc:  # network / proxy problems
        sys.exit(
            f"Download failed: {exc}\n\nManual option: open https://grouplens.org/datasets/movielens/ ,\n"
            "download 'ml-latest-small.zip' and extract it so that the files are at\n"
            "    data/ml-latest-small/movies.csv, ratings.csv, tags.csv"
        )
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        zf.extractall(target)
    print("Done. Files are in data/ml-latest-small/")


if __name__ == "__main__":
    main()
