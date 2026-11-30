"""Module 5 - Collaborative Filtering: SVD matrix factorization on the user-item matrix."""
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds

from . import config


class SVDRecommender:
    """Learns hidden user / movie factors from rating patterns.

    Steps
    -----
    1. Build a sparse user x movie matrix of ratings.
    2. Subtract each user's mean rating (so "generous" and "harsh" raters are comparable).
    3. Factorise with truncated SVD:  R_centered ~ U . S . Vt
    4. Predicted rating = user mean + (user factors) . (movie factors)
    """

    def __init__(self, n_factors: int = config.N_FACTORS, random_state: int = config.RANDOM_STATE):
        self.n_factors = n_factors
        self.random_state = random_state

    # ------------------------------------------------------------------ fit
    def fit(self, ratings: pd.DataFrame) -> "SVDRecommender":
        self.user_ids = np.sort(ratings["userId"].unique())
        self.movie_ids = np.sort(ratings["movieId"].unique())
        self.u_index: Dict[int, int] = {int(u): i for i, u in enumerate(self.user_ids)}
        self.m_index: Dict[int, int] = {int(m): i for i, m in enumerate(self.movie_ids)}
        n_users, n_items = len(self.user_ids), len(self.movie_ids)
        if min(n_users, n_items) < 2:
            raise ValueError("Need at least 2 users and 2 movies to fit the SVD model.")

        rows = ratings["userId"].map(self.u_index).to_numpy()
        cols = ratings["movieId"].map(self.m_index).to_numpy()
        vals = ratings["rating"].to_numpy(dtype=float)

        self.global_mean = float(vals.mean())
        self.user_mean = np.bincount(rows, weights=vals, minlength=n_users) / np.maximum(
            np.bincount(rows, minlength=n_users), 1
        )
        item_counts = np.bincount(cols, minlength=n_items)
        self.item_mean = np.where(
            item_counts > 0,
            np.bincount(cols, weights=vals, minlength=n_items) / np.maximum(item_counts, 1),
            self.global_mean,
        )

        # Raw ratings (used to look up what each user has already seen) ...
        self.matrix = csr_matrix((vals, (rows, cols)), shape=(n_users, n_items))
        # ... and the mean-centred version that is actually factorised.
        centered = csr_matrix((vals - self.user_mean[rows], (rows, cols)), shape=(n_users, n_items))

        k = max(1, min(self.n_factors, min(n_users, n_items) - 1))
        rng = np.random.default_rng(self.random_state)
        U, s, Vt = svds(centered, k=k, v0=rng.standard_normal(min(n_users, n_items)))
        order = np.argsort(-s)
        U, s, Vt = U[:, order], s[order], Vt[order, :]

        self.user_factors = U * s            # (n_users, k)
        self.item_factors = Vt.T             # (n_items, k)
        norms = np.linalg.norm(self.item_factors, axis=1, keepdims=True)
        self._item_unit = self.item_factors / np.where(norms == 0, 1.0, norms)
        return self

    # ------------------------------------------------------------- lookups
    def knows_user(self, user_id: int) -> bool:
        return int(user_id) in self.u_index

    def knows_movie(self, movie_id: int) -> bool:
        return int(movie_id) in self.m_index

    def user_history(self, user_id: int) -> Tuple[np.ndarray, np.ndarray]:
        """(movie_ids, ratings) the user has rated in the training data."""
        row = self.matrix[self.u_index[int(user_id)]]
        return self.movie_ids[row.indices], row.data.copy()

    # --------------------------------------------------------- predictions
    def predict_many(self, user_ids, movie_ids) -> np.ndarray:
        """Predict ratings for aligned arrays of user ids and movie ids.

        Falls back to the user mean / movie mean / global mean for unseen ids.
        """
        ui = np.array([self.u_index.get(int(u), -1) for u in user_ids])
        mi = np.array([self.m_index.get(int(m), -1) for m in movie_ids])
        pred = np.full(len(ui), self.global_mean, dtype=float)

        only_user = (ui >= 0) & (mi < 0)
        only_item = (ui < 0) & (mi >= 0)
        both = (ui >= 0) & (mi >= 0)
        pred[only_user] = self.user_mean[ui[only_user]]
        pred[only_item] = self.item_mean[mi[only_item]]
        pred[both] = self.user_mean[ui[both]] + np.einsum(
            "ij,ij->i", self.user_factors[ui[both]], self.item_factors[mi[both]]
        )
        return np.clip(pred, 0.5, 5.0)

    def predict(self, user_id: int, movie_id: int) -> float:
        return float(self.predict_many([user_id], [movie_id])[0])

    def scores_for_user(self, user_id: int) -> np.ndarray:
        """Predicted rating for every movie in self.movie_ids."""
        ui = self.u_index[int(user_id)]
        pred = self.user_mean[ui] + self.item_factors @ self.user_factors[ui]
        return np.clip(pred, 0.5, 5.0)

    def item_similarity(self, movie_id: int) -> np.ndarray:
        """Cosine similarity between one movie's latent factors and all others."""
        mi = self.m_index[int(movie_id)]
        return self._item_unit @ self._item_unit[mi]

    def recommend(self, user_id: int, n: int = 10) -> np.ndarray:
        """Top-n unseen movie ids by predicted rating (collaborative filtering only)."""
        scores = self.scores_for_user(user_id)
        seen, _ = self.user_history(user_id)
        scores[[self.m_index[int(m)] for m in seen]] = -np.inf
        return self.movie_ids[np.argsort(-scores)[:n]]
