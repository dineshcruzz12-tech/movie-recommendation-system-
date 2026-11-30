"""Train on 80% of the ratings, evaluate on 20%, and save artifacts/metrics.json.

Usage:
    python run_evaluation.py
    python run_evaluation.py --k 10 --max-users 300
"""
import argparse
import json

from recommender import config
from recommender.data_loader import load_movies, load_ratings, load_tags
from recommender.evaluation import evaluate_all
from recommender.features import build_tfidf
from recommender.content_based import ContentBasedRecommender
from recommender.preprocessing import build_movie_features, clean_movies, clean_ratings


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the recommender models.")
    parser.add_argument("--k", type=int, default=10, help="list length for Precision@K / Recall@K")
    parser.add_argument("--max-users", type=int, default=300, help="users sampled for ranking metrics")
    parser.add_argument("--factors", type=int, default=config.N_FACTORS, help="SVD latent factors")
    args = parser.parse_args()

    print("Loading and cleaning data ...")
    movies = build_movie_features(clean_movies(load_movies()), load_tags())
    ratings = clean_ratings(load_ratings())
    _, tfidf = build_tfidf(movies["text"])
    content = ContentBasedRecommender(movies, tfidf)

    print("Training and evaluating (this takes a minute) ...")
    results = evaluate_all(movies, content, ratings, k=args.k, max_users=args.max_users, n_factors=args.factors)

    config.ARTIFACT_DIR.mkdir(exist_ok=True)
    out = config.ARTIFACT_DIR / "metrics.json"
    out.write_text(json.dumps(results, indent=2))

    d, r = results["dataset"], results["rmse"]
    print(f"\nDataset: {d['users']} users, {d['movies_with_ratings']} movies, {d['ratings']} ratings")
    print(f"\nRMSE (lower is better)")
    print(f"  SVD collaborative filtering : {r['svd']:.4f}")
    print(f"  Baseline - user mean        : {r['baseline_user_mean']:.4f}")
    print(f"  Baseline - global mean      : {r['baseline_global_mean']:.4f}")
    print(f"\nRanking quality @ {args.k} (relevant = test rating >= {config.RELEVANCE_THRESHOLD})")
    print(f"  {'model':<34}{'precision':>10}{'recall':>10}")
    for name, m in results["ranking"].items():
        print(f"  {name:<34}{m['precision']:>10.4f}{m['recall']:>10.4f}")
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
