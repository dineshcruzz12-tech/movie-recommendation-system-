import numpy as np
import pytest

from recommender.collaborative import SVDRecommender
from recommender.evaluation import evaluate_all, rating_prediction_report, split_ratings


def test_content_similar_movies_share_genres(service):
    for movie_id in (5, 17, 60):
        genres = set(service.content.movies.set_index("movieId").loc[movie_id, "genre_list"])
        top = service.content.similar_movies(movie_id, n=3)
        assert movie_id not in top["movieId"].tolist()
        assert all(genres & set(g.split("|")) for g in top["genres"])


def test_svd_predictions_in_range_and_fallbacks(service):
    svd = service.collab
    preds = svd.predict_many([1, 2, 99999, 1, 99999], [1, 2, 3, 99999, 99999])
    assert np.all((preds >= 0.5) & (preds <= 5.0))
    assert svd.predict(99999, 99999) == pytest.approx(np.clip(svd.global_mean, 0.5, 5.0))


def test_svd_recommend_excludes_seen(service):
    svd = service.collab
    seen = set(svd.user_history(3)[0])
    assert not (set(svd.recommend(3, 20)) & seen)


def test_svd_requires_enough_data():
    import pandas as pd
    with pytest.raises(ValueError):
        SVDRecommender().fit(pd.DataFrame({"userId": [1], "movieId": [1], "rating": [4.0]}))


def test_hybrid_excludes_seen_and_respects_alpha(service):
    seen = set(service.collab.user_history(7)[0])
    for alpha in (0.0, 0.5, 1.0):
        recs = service.hybrid.recommend_for_user(7, n=10, alpha=alpha)
        assert len(recs) == 10
        assert not (set(recs["movieId"]) & seen)
        assert recs["score"].between(0, 1).all()
    a = service.hybrid.recommend_for_user(7, 10, alpha=0.0)["movieId"].tolist()
    b = service.hybrid.recommend_for_user(7, 10, alpha=1.0)["movieId"].tolist()
    assert a != b


def test_hybrid_unknown_ids_raise(service):
    with pytest.raises(KeyError):
        service.hybrid.recommend_for_user(123456)
    with pytest.raises(KeyError):
        service.hybrid.similar_movies(123456)


def test_hybrid_similar_handles_movie_without_ratings(service):
    mystery = service.movies[service.movies["title"].str.startswith("Mystery")]["movieId"].iloc[0]
    out = service.hybrid.similar_movies(int(mystery), n=5)      # never rated -> content only
    assert len(out) == 5


def test_split_has_no_overlap_and_right_size(service):
    train, test = split_ratings(service.ratings, 0.2)
    assert len(train) + len(test) == len(service.ratings)
    keys = lambda df: set(zip(df.userId, df.movieId))
    assert not (keys(train) & keys(test))
    assert 0.15 < len(test) / len(service.ratings) < 0.25


def test_evaluation_report(service):
    results = evaluate_all(service.movies, service.content, service.ratings, max_users=30, n_factors=10)
    assert results["rmse"]["svd"] < results["rmse"]["baseline_global_mean"] + 0.2
    assert "popularity_baseline" in results["ranking"]
    for m in results["ranking"].values():
        assert 0.0 <= m["precision"] <= 1.0 and 0.0 <= m["recall"] <= 1.0
