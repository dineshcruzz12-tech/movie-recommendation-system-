"""Central configuration. Paths can be overridden with environment variables."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Folder that contains movies.csv, ratings.csv, tags.csv (MovieLens "latest-small").
DATA_DIR = Path(os.getenv("MOVIELENS_DIR", ROOT / "data" / "ml-latest-small"))

# Where evaluation results (metrics.json) are written.
ARTIFACT_DIR = ROOT / "artifacts"

MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"

RANDOM_STATE = 42

# Model hyper-parameters
N_FACTORS = 50          # latent factors kept by the SVD
TFIDF_MAX_FEATURES = 5000
DEFAULT_ALPHA = 0.7     # user recommendations: 1.0 = collaborative only, 0.0 = content only
DEFAULT_ITEM_ALPHA = 0.5  # "similar movies" blend of item-item collaborative vs content
RELEVANCE_THRESHOLD = 4.0  # a test rating >= this counts as "relevant" for precision
