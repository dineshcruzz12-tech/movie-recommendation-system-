"""Streamlit user interface.

Run:   streamlit run app/streamlit_app.py

The UI talks to the FastAPI backend (API_URL, default http://127.0.0.1:8000) when it is
running. If the backend is not reachable it falls back to using the models directly,
so a single command is enough to try the project.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `recommender` importable

import pandas as pd
import requests
import streamlit as st

from recommender import config
from recommender.service import RecommenderService, load_metrics

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")


# --------------------------------------------------------------------- backend
@st.cache_resource(show_spinner="Loading data and training models (first run only)...")
def local_service() -> RecommenderService:
    return RecommenderService()


def api_available() -> bool:
    try:
        return requests.get(f"{API_URL}/health", timeout=1.5).ok
    except requests.RequestException:
        return False


class Backend:
    """Same interface whether the data comes from the API or from local models."""

    def __init__(self):
        self.use_api = api_available()

    def _get(self, path, **params):
        resp = requests.get(f"{API_URL}{path}", params=params, timeout=30)
        if resp.status_code == 404:
            raise KeyError(resp.json().get("detail", "not found"))
        resp.raise_for_status()
        return resp.json()

    def search(self, query, limit=30):
        return self._get("/movies", query=query, limit=limit) if self.use_api else local_service().search_movies(query, limit)

    def similar(self, movie_id, n, alpha):
        return self._get(f"/recommend/movie/{movie_id}", n=n, alpha=alpha) if self.use_api else local_service().similar(movie_id, n, alpha)

    def for_user(self, user_id, n, alpha):
        if self.use_api:
            return self._get(f"/recommend/user/{user_id}", n=n, alpha=alpha)
        return local_service().for_user(user_id, n, alpha)

    def top_rated(self, user_id, n=8):
        if self.use_api:
            return self._get(f"/users/{user_id}/top-rated", n=n)
        return local_service().user_top_rated(user_id, n)

    def popular(self, n):
        return self._get("/popular", n=n) if self.use_api else local_service().popular(n)


def show_table(records, extra_cols=()):
    if not records:
        st.info("No results.")
        return
    df = pd.DataFrame(records)
    df.insert(0, "#", range(1, len(df) + 1))
    cols = ["#", "title", "genres", "year", *[c for c in extra_cols if c in df.columns], "score"]
    cols = [c for c in cols if c in df.columns]
    st.dataframe(
        df[cols],
        hide_index=True,
        column_config={
            "title": "Title",
            "genres": "Genres",
            "year": st.column_config.NumberColumn("Year", format="%d"),
            "rating": st.column_config.NumberColumn("Your rating", format="%.1f"),
            "predicted_rating": st.column_config.NumberColumn("Predicted rating", format="%.2f"),
            "score": st.column_config.ProgressColumn("Match", min_value=0.0, max_value=1.0, format="%.2f"),
        },
    )


# -------------------------------------------------------------------------- UI
backend = Backend()

st.title("🎬 Movie Recommendation System")
st.caption("Hybrid recommender: content-based filtering (TF-IDF + cosine similarity) "
           "+ collaborative filtering (SVD) on the MovieLens dataset.")

with st.sidebar:
    st.header("Settings")
    n_results = st.slider("Number of recommendations", 5, 30, 10)
    st.markdown(f"**Backend:** {'FastAPI at ' + API_URL if backend.use_api else 'local models (API not running)'}")
    st.divider()
    st.caption("alpha controls the blend: 0 = content only, 1 = collaborative only.")

try:
    if not backend.use_api:
        local_service()
except FileNotFoundError as err:
    st.error(str(err))
    st.stop()

tab_movie, tab_user, tab_eval = st.tabs(["🎞️ Similar movies", "👤 For a user", "📊 Model evaluation"])

with tab_movie:
    st.subheader("Pick a movie you like")
    query = st.text_input("Search by title", value="Toy Story")
    matches = backend.search(query, limit=30)
    if not matches:
        st.warning("No movie matches that search.")
    else:
        labels = {f"{m['title']}  ({m['genres'] or 'no genres'})": m["movieId"] for m in matches}
        choice = st.selectbox("Select a movie", list(labels))
        alpha_item = st.slider("Blend (alpha)", 0.0, 1.0, config.DEFAULT_ITEM_ALPHA, 0.1, key="alpha_item",
                               help="0 = only genre/tag similarity, 1 = only 'people who liked this also liked'")
        if st.button("Recommend", type="primary", key="btn_movie"):
            st.write(f"#### Because you like **{choice.split('  (')[0]}**")
            show_table(backend.similar(labels[choice], n_results, alpha_item))

with tab_user:
    st.subheader("Personalised recommendations for an existing user")
    user_id = st.number_input("User ID (MovieLens users are numbered from 1)", min_value=1, value=1, step=1)
    alpha_user = st.slider("Blend (alpha)", 0.0, 1.0, config.DEFAULT_ALPHA, 0.1, key="alpha_user",
                           help="0 = content-based only, 1 = collaborative filtering only")
    if st.button("Get recommendations", type="primary", key="btn_user"):
        try:
            st.write(f"#### Movies this user rated highest")
            show_table(backend.top_rated(int(user_id)), extra_cols=("rating",))
            st.write(f"#### Recommended for user {int(user_id)}")
            show_table(backend.for_user(int(user_id), n_results, alpha_user), extra_cols=("predicted_rating",))
        except KeyError:
            st.warning(f"User {int(user_id)} is not in the dataset. Showing popular movies instead.")
            show_table(backend.popular(n_results))

with tab_eval:
    st.subheader("Model evaluation")
    metrics = load_metrics()
    if metrics is None:
        st.info("No results yet. Run `python run_evaluation.py` in the terminal, then refresh this page.")
    else:
        d, r, s = metrics["dataset"], metrics["rmse"], metrics["settings"]
        st.caption(f"{d['users']} users · {d['movies_with_ratings']} movies · {d['ratings']} ratings "
                   f"(train {d['train_ratings']} / test {d['test_ratings']})")
        c1, c2, c3 = st.columns(3)
        c1.metric("RMSE - SVD", f"{r['svd']:.4f}")
        c2.metric("RMSE - user-mean baseline", f"{r['baseline_user_mean']:.4f}")
        c3.metric("RMSE - global-mean baseline", f"{r['baseline_global_mean']:.4f}")
        st.write(f"**Ranking quality @ {s['k']}** (a movie is relevant if the user's test rating ≥ {s['relevance_threshold']})")
        table = pd.DataFrame(metrics["ranking"]).T[["precision", "recall", "users_evaluated"]]
        st.dataframe(table)
        st.caption("Precision/recall are low in absolute terms because each user has rated only a tiny "
                   "fraction of all movies - compare the models against each other and the popularity baseline.")
