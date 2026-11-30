"""Hybrid model: blends collaborative filtering (SVD) with content-based filtering (TF-IDF)."""
import numpy as np
import pandas as pd

from . import config
from .collaborative import SVDRecommender
from .content_based import ContentBasedRecommender


def _minmax(x: np.ndarray) -> np.ndarray:
    """Rescale to 0-1 so the two models' scores can be blended fairly."""
    if len(x) == 0:
        return x
    lo, hi = np.min(x), np.max(x)
    return np.zeros_like(x, dtype=float) if hi - lo < 1e-12 else (x - lo) / (hi - lo)


def _fill_nan(x: np.ndarray) -> np.ndarray:
    """Replace NaN (movie unknown to the collaborative model) with the average score,
    so such movies are neither boosted nor punished - the content score decides."""
    x = x.copy()
    mask = np.isnan(x)
    if mask.all():
        return np.zeros_like(x)
    x[mask] = np.nanmean(x)
    return x


class HybridRecommender:
    def __init__(self, content: ContentBasedRecommender, collab: SVDRecommender):
        self.content = content
        self.collab = collab
        self.movies = content.movies
        self.movie_ids = content.movie_ids
        # position of every movie (in `movies` order) inside the collaborative model, or -1
        self._collab_cols = np.array([collab.m_index.get(int(m), -1) for m in self.movie_ids])

    def _to_movie_order(self, collab_values: np.ndarray) -> np.ndarray:
        out = np.full(len(self.movies), np.nan)
        known = self._collab_cols >= 0
        out[known] = collab_values[self._collab_cols[known]]
        return out

    def _result(self, idx: np.ndarray, score: np.ndarray, **extra) -> pd.DataFrame:
        out = self.movies.iloc[idx][["movieId", "title", "genres", "year"]].copy()
        out["score"] = score
        for name, values in extra.items():
            out[name] = values
        return out.reset_index(drop=True)

    # ------------------------------------------------------- personalised
    def recommend_for_user(self, user_id: int, n: int = 10, alpha: float = config.DEFAULT_ALPHA) -> pd.DataFrame:
        """Top-n unseen movies for an existing user.

        score = alpha * collaborative + (1 - alpha) * content   (both scaled to 0-1)
        """
        if not self.collab.knows_user(user_id):
            raise KeyError(f"Unknown user id {user_id}")
        seen_ids, seen_ratings = self.collab.user_history(user_id)

        collab_raw = self._to_movie_order(self.collab.scores_for_user(user_id))
        content_raw = self.content.profile_scores(seen_ids, seen_ratings)

        cand = np.flatnonzero(~np.isin(self.movie_ids, seen_ids))
        collab_c = _fill_nan(collab_raw[cand])
        content_c = content_raw[cand]
        score = alpha * _minmax(collab_c) + (1 - alpha) * _minmax(content_c)

        top = np.argsort(-score)[:n]
        idx = cand[top]
        return self._result(
            idx,
            score[top],
            predicted_rating=collab_raw[idx],
            content_score=content_raw[idx],
        )

    # --------------------------------------------------------- item-based
    def similar_movies(self, movie_id: int, n: int = 10, alpha: float = config.DEFAULT_ITEM_ALPHA) -> pd.DataFrame:
        """Movies similar to `movie_id`: content similarity blended with item-item
        similarity learned from ratings. Movies without ratings use content only."""
        if movie_id not in self.content:
            raise KeyError(f"Unknown movie id {movie_id}")
        self_pos = self.content.index[int(movie_id)]
        content_sims = self.content.similarity_to(movie_id)
        cand = np.flatnonzero(np.arange(len(self.movies)) != self_pos)

        if self.collab.knows_movie(movie_id) and alpha > 0:
            collab_sims = _fill_nan(self._to_movie_order(self.collab.item_similarity(movie_id))[cand])
            score = alpha * _minmax(collab_sims) + (1 - alpha) * _minmax(content_sims[cand])
        else:
            score = content_sims[cand]

        top = np.argsort(-score)[:n]
        return self._result(cand[top], score[top], content_score=content_sims[cand][top])
