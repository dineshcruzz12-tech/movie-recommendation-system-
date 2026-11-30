"""Ties all modules together. Used by both the FastAPI backend and the Streamlit UI."""
import json
from pathlib import Path
from typing import Optional

import pandas as pd

from . import config
from .collaborative import SVDRecommender
from .content_based import ContentBasedRecommender
from .data_loader import load_movies, load_ratings, load_tags
from .features import build_tfidf
from .hybrid import HybridRecommender
from .popularity import PopularityRecommender
from .preprocessing import build_movie_features, clean_movies, clean_ratings


def to_records(df: pd.DataFrame) -> list:
    """DataFrame -> list of plain dicts (NaN -> None, numpy types -> Python types)."""
    return json.loads(df.to_json(orient="records"))


class RecommenderService:
    """Loads the data and fits every model once (takes a few seconds on MovieLens-small)."""

    def __init__(self, data_dir: Optional[Path] = None, n_factors: int = config.N_FACTORS):
        movies = clean_movies(load_movies(data_dir))
        self.ratings = clean_ratings(load_ratings(data_dir))
        tags = load_tags(data_dir)

        self.movies = build_movie_features(movies, tags)
        self.vectorizer, tfidf = build_tfidf(self.movies["text"])
        self.content = ContentBasedRecommender(self.movies, tfidf)
        self.collab = SVDRecommender(n_factors=n_factors).fit(self.ratings)
        self.hybrid = HybridRecommender(self.content, self.collab)
        self.popularity = PopularityRecommender(self.movies, self.ratings)

    # -------------------------------------------------------------- queries
    def stats(self) -> dict:
        return {
            "movies": int(len(self.movies)),
            "users": int(len(self.collab.user_ids)),
            "ratings": int(len(self.ratings)),
        }

    def search_movies(self, query: str = "", limit: int = 20) -> list:
        m = self.movies
        if query.strip():
            m = m[m["title"].str.contains(query.strip(), case=False, regex=False)]
        return to_records(m.head(limit)[["movieId", "title", "genres", "year"]])

    def get_movie(self, movie_id: int) -> Optional[dict]:
        m = self.movies[self.movies["movieId"] == int(movie_id)]
        return to_records(m[["movieId", "title", "genres", "year"]])[0] if len(m) else None

    def similar(self, movie_id: int, n: int = 10, alpha: float = config.DEFAULT_ITEM_ALPHA) -> list:
        return to_records(self.hybrid.similar_movies(movie_id, n, alpha)[["movieId", "title", "genres", "year", "score"]])

    def for_user(self, user_id: int, n: int = 10, alpha: float = config.DEFAULT_ALPHA) -> list:
        recs = self.hybrid.recommend_for_user(user_id, n, alpha)
        return to_records(recs[["movieId", "title", "genres", "year", "score", "predicted_rating"]])

    def popular(self, n: int = 10) -> list:
        return to_records(self.popularity.top(n))

    def user_top_rated(self, user_id: int, n: int = 10) -> list:
        ids, ratings = self.collab.user_history(user_id)
        df = pd.DataFrame({"movieId": ids, "rating": ratings}).sort_values("rating", ascending=False).head(n)
        df = df.merge(self.movies[["movieId", "title", "genres", "year"]], on="movieId")
        return to_records(df)

    def knows_user(self, user_id: int) -> bool:
        return self.collab.knows_user(user_id)


def load_metrics() -> Optional[dict]:
    """Read the results written by run_evaluation.py (if it has been run)."""
    path = config.ARTIFACT_DIR / "metrics.json"
    return json.loads(path.read_text()) if path.exists() else None
