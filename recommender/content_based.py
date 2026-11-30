"""Module 4 - Content-Based Filtering using cosine similarity on TF-IDF vectors."""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import linear_kernel


class ContentBasedRecommender:
    """Recommends movies whose genres/tags look like a given movie (or a user's taste)."""

    def __init__(self, movies: pd.DataFrame, tfidf_matrix: csr_matrix):
        self.movies = movies.reset_index(drop=True)
        self.matrix = tfidf_matrix.tocsr()
        self.movie_ids = self.movies["movieId"].to_numpy()
        self.index = {int(mid): i for i, mid in enumerate(self.movie_ids)}

    def __contains__(self, movie_id: int) -> bool:
        return int(movie_id) in self.index

    def similarity_to(self, movie_id: int) -> np.ndarray:
        """Cosine similarity of one movie against every movie (aligned with self.movies)."""
        i = self.index[int(movie_id)]
        # TF-IDF rows are L2-normalised, so linear_kernel == cosine similarity.
        return linear_kernel(self.matrix[i], self.matrix).ravel()

    def similar_movies(self, movie_id: int, n: int = 10) -> pd.DataFrame:
        sims = self.similarity_to(movie_id)
        sims[self.index[int(movie_id)]] = -1.0  # never recommend the movie itself
        top = np.argsort(-sims)[:n]
        out = self.movies.iloc[top][["movieId", "title", "genres", "year"]].copy()
        out["score"] = sims[top]
        return out.reset_index(drop=True)

    def profile_scores(self, rated_movie_ids, ratings) -> np.ndarray:
        """Score every movie against a user's taste profile.

        The profile is the average TF-IDF vector of the movies the user rated,
        weighted by how much *above their own average* they rated each one.
        """
        rows = [self.index[int(m)] for m in rated_movie_ids if int(m) in self.index]
        r = np.asarray([rt for m, rt in zip(rated_movie_ids, ratings) if int(m) in self.index], dtype=float)
        if len(rows) == 0:
            return np.zeros(len(self.movies))
        weights = np.clip(r - r.mean(), 0, None)
        if weights.sum() == 0:           # user rated everything the same -> equal weights
            weights = np.ones(len(rows))
        profile = csr_matrix(weights) @ self.matrix[rows]
        return (self.matrix @ profile.T).toarray().ravel()
