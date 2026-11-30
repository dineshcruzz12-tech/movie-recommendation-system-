# 🎬 Movie Recommendation System using Machine Learning

A hybrid movie recommender built on the [MovieLens](https://grouplens.org/datasets/movielens/) dataset.
It combines **content-based filtering** (TF-IDF + cosine similarity) with **collaborative filtering**
(SVD matrix factorization), exposes the models through a **FastAPI** backend, and provides a
**Streamlit** web interface.

> Internship project – Cynaris Solutions Private Limited · Garden City University, B.E. Information Science
> Author: Dinesh S (23BEIS109)

---

## Features

| Module (report Table 2.2) | File | What it does |
|---|---|---|
| 1. Data Loading | `recommender/data_loader.py` | Reads `movies.csv`, `ratings.csv`, `tags.csv` |
| 2. Data Preprocessing | `recommender/preprocessing.py` | Removes duplicates / missing values, extracts release year, splits genres, aggregates tags |
| 3. Feature Extraction | `recommender/features.py` | TF-IDF vectors from genres + tags (scikit-learn) |
| 4. Content-Based Filtering | `recommender/content_based.py` | Cosine similarity between movies; user taste profiles |
| 5. Collaborative Filtering | `recommender/collaborative.py` | Sparse user–item matrix (SciPy) + truncated SVD |
| 6. Recommendation Engine | `recommender/hybrid.py`, `recommender/service.py` | Blends both models: `score = α·collaborative + (1−α)·content` |
| 7. User Interface | `app/streamlit_app.py`, `api/main.py` | Streamlit UI + FastAPI endpoints |
| 8. Model Evaluation | `recommender/evaluation.py`, `run_evaluation.py` | RMSE, Precision@K, Recall@K vs. baselines |

Extra: a popularity baseline (`recommender/popularity.py`) used for comparison and as a cold-start fallback.

## Architecture

```mermaid
flowchart LR
    A[MovieLens CSVs] --> B[Preprocessing]
    B --> C[TF-IDF features<br/>genres + tags]
    B --> D[User-item sparse matrix]
    C --> E[Content-based<br/>cosine similarity]
    D --> F[Collaborative<br/>SVD factors]
    E --> G[Hybrid engine<br/>α-weighted blend]
    F --> G
    G --> H[FastAPI backend]
    H --> I[Streamlit UI]
    G --> J[Evaluation<br/>RMSE · Precision@K]
```

## Project structure

```
movie-recommendation-system/
├── recommender/          # the machine-learning package (all the logic lives here)
├── api/main.py           # FastAPI backend
├── app/streamlit_app.py  # Streamlit user interface
├── scripts/download_data.py
├── run_evaluation.py     # train/test split + metrics -> artifacts/metrics.json
├── tests/                # pytest tests (use a tiny synthetic dataset)
├── data/                 # MovieLens files go here (not committed to git)
├── .vscode/              # one-click run configurations for VS Code
└── requirements.txt
```

## Quick start

**Prerequisites:** Python 3.9+ and Git.

```bash
# 1. Get the code
git clone https://github.com/<your-username>/movie-recommendation-system.git
cd movie-recommendation-system

# 2. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate            # Windows (PowerShell / CMD)
source .venv/bin/activate         # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download the MovieLens dataset (~1 MB) into data/
python scripts/download_data.py

# 5. Evaluate the models (writes artifacts/metrics.json)
python run_evaluation.py

# 6. Start the user interface
streamlit run app/streamlit_app.py
```

The first launch of the UI trains the models in a few seconds, then opens
<http://localhost:8501>.

### Run the backend API as well (optional)

Open a second terminal (with the virtual environment activated):

```bash
uvicorn api.main:app --reload
```

Interactive API docs: <http://127.0.0.1:8000/docs>. When the API is running, the Streamlit UI
automatically uses it (the sidebar shows which backend is active); otherwise it uses the models directly.

| Endpoint | Purpose |
|---|---|
| `GET /health` | Server status and dataset size |
| `GET /movies?query=toy` | Search movies by title |
| `GET /recommend/movie/{movie_id}?n=10&alpha=0.5` | Movies similar to a given movie |
| `GET /recommend/user/{user_id}?n=10&alpha=0.7` | Personalised hybrid recommendations |
| `GET /users/{user_id}/top-rated` | What the user rated highest |
| `GET /popular` | Popularity baseline |
| `GET /metrics` | Results of `run_evaluation.py` |

## Running in VS Code

1. **File → Open Folder…** and select the project folder.
2. Open a terminal (**Terminal → New Terminal**) and run steps 2–4 from *Quick start*.
3. Press **Ctrl+Shift+P → "Python: Select Interpreter"** and choose the one inside `.venv`.
4. Press **F5** (or open **Run and Debug**) and pick a ready-made configuration:
   *Run evaluation*, *FastAPI backend* or *Streamlit UI*.
5. Run the tests from the **Testing** sidebar, or with `pytest` in the terminal.

## How it works

**Content-based filtering.** Each movie's genres (weighted ×2) and user tags are turned into a TF-IDF
vector. The similarity of two movies is the cosine of the angle between their vectors, so movies with
similar genres/tags score high even if no user has rated them (useful for new movies).

**Collaborative filtering.** Ratings form a sparse user × movie matrix. Each user's mean rating is
subtracted, and truncated SVD (`scipy.sparse.linalg.svds`, 50 factors) learns hidden taste factors
for users and movies. Predicted rating = user mean + user factors · movie factors.

**Hybrid.** Both score lists are rescaled to 0–1 and blended with a weight `alpha`
(`1` = collaborative only, `0` = content only). For a user, the content score compares each movie to a
profile built from the movies they rated above their own average. For "similar movies", the
collaborative part is the similarity of movie factors learned from ratings.

**Evaluation.** Each user's ratings are split 80 / 20. **RMSE** measures rating-prediction error against
"global mean" and "user mean" baselines. **Precision@K / Recall@K** check whether the top-K
recommendations contain movies the user later rated ≥ 4. These numbers are naturally low (a user has
rated only a tiny fraction of the catalogue), so compare models *against each other* and against the
popularity baseline. `DEFAULT_ALPHA` in `recommender/config.py` is a starting value – use the
`hybrid (alpha=…)` rows printed by `run_evaluation.py` to pick the best one for your data.

## Tests

```bash
pytest
```

The tests build a tiny fake dataset in MovieLens format, so they run without downloading anything.

## Publishing to GitHub

```bash
git init
git add .
git commit -m "Initial commit: movie recommendation system"
git branch -M main
git remote add origin https://github.com/<your-username>/movie-recommendation-system.git
git push -u origin main
```

(Create the empty repository on github.com first. Do **not** tick "Add a README".)

## Ideas for future work

- Hyper-parameter tuning (number of factors, TF-IDF settings, `alpha`)
- Implicit-feedback models (ALS) or neural recommenders
- Cold-start flow: let a new user rate a few movies and get recommendations immediately
- Deployment (Docker, Streamlit Community Cloud)

## Data & licence

The MovieLens dataset belongs to GroupLens Research and is used here for education; it is not included
in this repository – `scripts/download_data.py` fetches it. Please read the dataset's usage terms at
<https://grouplens.org/datasets/movielens/>. The code is released under the MIT licence (see `LICENSE`).
