"""Module 8 - Model Evaluation: RMSE (rating prediction) and Precision@K / Recall@K (ranking)."""
from typing import Callable, Dict, Sequence, Tuple

import numpy as np
import pandas as pd

from . import config
from .collaborative import SVDRecommender
from .content_based import ContentBasedRecommender
from .hybrid import HybridRecommender
from .popularity import PopularityRecommender

DEFAULT_ALPHAS = (0.0, 0.3, 0.5, 0.7, 0.9)


def split_ratings(ratings: pd.DataFrame, test_size: float = 0.2,
                  seed: int = config.RANDOM_STATE) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Per-user random hold-out: ~test_size of every user's ratings go to the test set.

    Users with fewer than 1/test_size ratings (5 by default) stay entirely in train,
    so every user has some training history.
    """
    shuffled = ratings.sample(frac=1.0, random_state=seed)
    position = shuffled.groupby("userId").cumcount()
    n_test = np.floor(shuffled.groupby("userId")["rating"].transform("size") * test_size)
    is_test = position < n_test
    return shuffled[~is_test].reset_index(drop=True), shuffled[is_test].reset_index(drop=True)


def rmse(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def rating_prediction_report(model: SVDRecommender, train: pd.DataFrame, test: pd.DataFrame) -> Dict[str, float]:
    """RMSE of the SVD model versus two naive baselines."""
    preds = model.predict_many(test["userId"].to_numpy(), test["movieId"].to_numpy())
    user_means = train.groupby("userId")["rating"].mean()
    baseline_user = test["userId"].map(user_means).fillna(train["rating"].mean())
    return {
        "svd": rmse(test["rating"], preds),
        "baseline_global_mean": rmse(test["rating"], np.full(len(test), train["rating"].mean())),
        "baseline_user_mean": rmse(test["rating"], baseline_user),
    }


def ranking_metrics(recommend_fn: Callable[[int, int], Sequence[int]], test: pd.DataFrame, k: int = 10,
                    threshold: float = config.RELEVANCE_THRESHOLD, max_users: int = 300,
                    seed: int = config.RANDOM_STATE) -> Dict[str, float]:
    """Precision@K and Recall@K averaged over users.

    A test movie is *relevant* if the user rated it >= threshold. `recommend_fn(user_id, k)`
    must return k movie ids the user has not rated in the training data.
    """
    relevant = test[test["rating"] >= threshold].groupby("userId")["movieId"].apply(set)
    users = np.array(relevant.index)
    if len(users) > max_users:
        users = np.random.default_rng(seed).choice(users, size=max_users, replace=False)

    precisions, recalls = [], []
    for u in users:
        recs = list(recommend_fn(int(u), k))
        hits = len(set(recs) & relevant[u])
        precisions.append(hits / k)
        recalls.append(hits / len(relevant[u]))
    return {
        "precision": float(np.mean(precisions)) if precisions else float("nan"),
        "recall": float(np.mean(recalls)) if recalls else float("nan"),
        "users_evaluated": int(len(users)),
    }


def evaluate_all(movies: pd.DataFrame, content: ContentBasedRecommender, ratings: pd.DataFrame,
                 k: int = 10, test_size: float = 0.2, alphas: Sequence[float] = DEFAULT_ALPHAS,
                 max_users: int = 300, n_factors: int = config.N_FACTORS) -> dict:
    """Train on 80% of the ratings, evaluate on the held-out 20%."""
    train, test = split_ratings(ratings, test_size)
    svd = SVDRecommender(n_factors=n_factors).fit(train)
    hybrid = HybridRecommender(content, svd)
    popularity = PopularityRecommender(movies, train)

    def seen(user_id):
        return svd.user_history(user_id)[0] if svd.knows_user(user_id) else []

    methods: Dict[str, Callable[[int, int], Sequence[int]]] = {
        "popularity_baseline": lambda u, n: popularity.recommend(n, exclude=seen(u)),
        "svd_only": lambda u, n: svd.recommend(u, n),
    }
    for a in alphas:
        label = "content_only (alpha=0.0)" if a == 0.0 else f"hybrid (alpha={a})"
        methods[label] = (lambda alpha: lambda u, n: hybrid.recommend_for_user(u, n, alpha)["movieId"].to_numpy())(a)

    # Only evaluate users that exist in the training set.
    test_known = test[test["userId"].isin(svd.user_ids)]
    ranking = {name: ranking_metrics(fn, test_known, k=k, max_users=max_users) for name, fn in methods.items()}

    return {
        "dataset": {
            "users": int(ratings["userId"].nunique()),
            "movies_with_ratings": int(ratings["movieId"].nunique()),
            "ratings": int(len(ratings)),
            "train_ratings": int(len(train)),
            "test_ratings": int(len(test)),
        },
        "settings": {"k": k, "relevance_threshold": config.RELEVANCE_THRESHOLD,
                     "n_factors": n_factors, "test_size": test_size},
        "rmse": rating_prediction_report(svd, train, test),
        "ranking": ranking,
    }
