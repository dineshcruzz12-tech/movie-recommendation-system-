"""Tiny fake dataset in the exact MovieLens CSV format, used only by the tests."""
from pathlib import Path

import numpy as np
import pandas as pd

GENRES = ["Action", "Comedy", "Drama", "Sci-Fi", "Horror", "Romance", "Animation", "Film-Noir"]
TAG_WORDS = {
    "Action": ["explosions", "chase"],
    "Comedy": ["funny", "witty"],
    "Drama": ["emotional", "moving"],
    "Sci-Fi": ["space", "future"],
    "Horror": ["scary", "ghost"],
    "Romance": ["love", "wedding"],
    "Animation": ["cartoon", "family"],
    "Film-Noir": ["detective", "shadows"],
}


def make_dataset(folder: Path, n_movies: int = 240, n_users: int = 100, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)

    movie_genres = []
    rows = []
    for mid in range(1, n_movies + 1):
        g = list(rng.choice(GENRES, size=rng.integers(1, 3), replace=False))
        movie_genres.append(g)
        rows.append((mid, f"Movie {mid} ({1980 + mid % 40})", "|".join(g)))
    rows.append((n_movies + 1, "Mystery Film (2001)", "(no genres listed)"))   # edge case
    rows.append((n_movies + 1, "Mystery Film (2001)", "(no genres listed)"))   # duplicate id
    pd.DataFrame(rows, columns=["movieId", "title", "genres"]).to_csv(folder / "movies.csv", index=False)

    ratings = []
    for uid in range(1, n_users + 1):
        fav = set(rng.choice(GENRES, size=2, replace=False))
        for mid in rng.choice(n_movies, size=45, replace=False) + 1:
            liked = bool(fav & set(movie_genres[mid - 1]))
            r = (4.3 if liked else 2.4) + rng.normal(0, 0.5)
            ratings.append((uid, int(mid), float(np.clip(round(r * 2) / 2, 0.5, 5.0)), 1_000_000 + len(ratings)))
    ratings.append(ratings[0][:3] + (9_999_999,))   # duplicate (user, movie) -> must be de-duplicated
    pd.DataFrame(ratings, columns=["userId", "movieId", "rating", "timestamp"]).to_csv(folder / "ratings.csv", index=False)

    tags = []
    for mid, g in enumerate(movie_genres, start=1):
        if rng.random() < 0.5:
            tags.append((1, mid, str(rng.choice(TAG_WORDS[g[0]])), 1_000_000))
    pd.DataFrame(tags, columns=["userId", "movieId", "tag", "timestamp"]).to_csv(folder / "tags.csv", index=False)
    return folder
