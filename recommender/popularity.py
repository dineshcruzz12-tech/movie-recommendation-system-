"""Popularity baseline (IMDB-style weighted rating). Used for comparison and as a fallback."""
import numpy as np
import pandas as pd


class PopularityRecommender:
    def __init__(self, movies: pd.DataFrame, ratings: pd.DataFrame, quantile: float = 0.8):
        stats = ratings.groupby("movieId")["rating"].agg(["count", "mean"])
        overall = ratings["rating"].mean()
        min_votes = stats["count"].quantile(quantile)
        v, r = stats["count"], stats["mean"]
        # Weighted rating: pulls movies with few votes toward the overall average.
        stats["weighted"] = (v / (v + min_votes)) * r + (min_votes / (v + min_votes)) * overall
        ranked = movies.merge(stats["weighted"].reset_index(), on="movieId", how="inner")
        self.ranked = ranked.sort_values("weighted", ascending=False).reset_index(drop=True)

    def top(self, n: int = 10, exclude=()) -> pd.DataFrame:
        pool = self.ranked
        if len(exclude):
            pool = pool[~pool["movieId"].isin(set(int(x) for x in exclude))]
        out = pool.head(n)[["movieId", "title", "genres", "year", "weighted"]].copy()
        out["score"] = out.pop("weighted") / 5.0   # scale to 0-1 for display
        return out.reset_index(drop=True)

    def recommend(self, n: int = 10, exclude=()) -> np.ndarray:
        return self.top(n, exclude)["movieId"].to_numpy()
