import pandas as pd

from recommender.data_loader import load_movies, load_ratings, load_tags
from recommender.preprocessing import aggregate_tags, build_movie_features, clean_movies, clean_ratings


def test_clean_movies_extracts_year_and_removes_duplicates(data_dir):
    movies = clean_movies(load_movies(data_dir))
    assert movies["movieId"].is_unique
    assert movies.loc[movies["movieId"] == 1, "year"].iloc[0] == 1981
    mystery = movies[movies["title"].str.startswith("Mystery")].iloc[0]
    assert mystery["genres"] == "" and mystery["genre_list"] == []


def test_clean_ratings_deduplicates_and_validates_range(data_dir):
    raw = load_ratings(data_dir)
    clean = clean_ratings(raw)
    assert len(clean) == len(raw) - 1                      # one duplicate (user, movie) pair removed
    assert not clean.duplicated(["userId", "movieId"]).any()
    assert clean["rating"].between(0.5, 5.0).all()


def test_clean_ratings_drops_missing_and_out_of_range():
    raw = pd.DataFrame({"userId": [1, 1, 2], "movieId": [1, 2, 3], "rating": [4.0, None, 9.0], "timestamp": [1, 2, 3]})
    assert len(clean_ratings(raw)) == 1


def test_tags_aggregated_and_text_built(data_dir):
    tags = load_tags(data_dir)
    agg = aggregate_tags(tags)
    assert agg["movieId"].is_unique
    feats = build_movie_features(clean_movies(load_movies(data_dir)), tags)
    row = feats[feats["genres"].str.contains("Sci-Fi")].iloc[0]
    assert "scifi" in row["text"]                          # "Sci-Fi" becomes a single token
