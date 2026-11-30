"""Module 2 - Data Preprocessing: clean the data and prepare movie metadata."""
import re

import pandas as pd

YEAR_RE = re.compile(r"\((\d{4})\)\s*$")
NO_GENRES = "(no genres listed)"


def clean_movies(movies: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicates / missing values, extract the release year, split genres."""
    m = movies.dropna(subset=["movieId", "title"]).drop_duplicates("movieId").copy()
    m["movieId"] = m["movieId"].astype(int)
    m["title"] = m["title"].astype(str).str.strip()
    m["year"] = pd.to_numeric(m["title"].str.extract(YEAR_RE)[0], errors="coerce").astype("Int64")
    m["genres"] = m["genres"].fillna("").replace(NO_GENRES, "")
    m["genre_list"] = m["genres"].apply(lambda g: [x for x in g.split("|") if x])
    return m.reset_index(drop=True)


def clean_ratings(ratings: pd.DataFrame) -> pd.DataFrame:
    """Drop missing/invalid rows; keep only the latest rating per (user, movie)."""
    r = ratings.dropna(subset=["userId", "movieId", "rating"]).copy()
    if "timestamp" in r.columns:
        r = r.sort_values("timestamp")
    r = r.drop_duplicates(["userId", "movieId"], keep="last")
    r = r[(r["rating"] >= 0.5) & (r["rating"] <= 5.0)]
    r["userId"] = r["userId"].astype(int)
    r["movieId"] = r["movieId"].astype(int)
    return r.reset_index(drop=True)


def aggregate_tags(tags: pd.DataFrame) -> pd.DataFrame:
    """One row per movie with all of its (lower-cased) tags joined into one string."""
    if tags.empty:
        return pd.DataFrame(columns=["movieId", "tags"])
    t = tags.dropna(subset=["movieId", "tag"]).copy()
    t["movieId"] = t["movieId"].astype(int)
    t["tag"] = t["tag"].astype(str).str.lower().str.strip()
    t = t[t["tag"] != ""]
    return t.groupby("movieId")["tag"].apply(" ".join).rename("tags").reset_index()


def _genre_tokens(genre_list) -> str:
    # "Sci-Fi" -> "scifi", "Film-Noir" -> "filmnoir" so each genre is a single token.
    return " ".join(g.lower().replace("-", "").replace(" ", "") for g in genre_list)


def build_movie_features(movies: pd.DataFrame, tags: pd.DataFrame) -> pd.DataFrame:
    """Add a `text` column (genres + tags) used for TF-IDF.

    Genres are repeated twice so they carry more weight than free-text tags.
    """
    m = movies.merge(aggregate_tags(tags), on="movieId", how="left")
    m["tags"] = m["tags"].fillna("")
    genre_text = m["genre_list"].apply(_genre_tokens)
    m["text"] = (genre_text + " " + genre_text + " " + m["tags"]).str.strip()
    return m
