"""FastAPI backend.

Run:   uvicorn api.main:app --reload
Docs:  http://127.0.0.1:8000/docs
"""
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import BaseModel

from recommender import config
from recommender.service import RecommenderService, load_metrics


class Movie(BaseModel):
    movieId: int
    title: str
    genres: str
    year: Optional[int] = None


class Recommendation(Movie):
    score: Optional[float] = None
    predicted_rating: Optional[float] = None


class UserMovie(Movie):
    rating: float


def create_app(data_dir: Optional[Path] = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = RecommenderService(data_dir)   # models are trained once at start-up
        yield

    app = FastAPI(title="Movie Recommendation API", version="1.0.0", lifespan=lifespan)

    def svc(request: Request) -> RecommenderService:
        return request.app.state.service

    @app.get("/health")
    def health(request: Request):
        return {"status": "ok", **svc(request).stats()}

    @app.get("/movies", response_model=List[Movie])
    def search_movies(request: Request, query: str = "", limit: int = Query(20, ge=1, le=200)):
        """Search movies by title (case-insensitive substring)."""
        return svc(request).search_movies(query, limit)

    @app.get("/popular", response_model=List[Recommendation])
    def popular(request: Request, n: int = Query(10, ge=1, le=50)):
        """Most popular movies (weighted rating) - a non-personalised baseline."""
        return svc(request).popular(n)

    @app.get("/recommend/movie/{movie_id}", response_model=List[Recommendation])
    def similar_movies(request: Request, movie_id: int, n: int = Query(10, ge=1, le=50),
                       alpha: float = Query(config.DEFAULT_ITEM_ALPHA, ge=0.0, le=1.0)):
        """Movies similar to the given movie (content similarity blended with rating patterns)."""
        try:
            return svc(request).similar(movie_id, n, alpha)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"Movie {movie_id} not found")

    @app.get("/recommend/user/{user_id}", response_model=List[Recommendation])
    def recommend_for_user(request: Request, user_id: int, n: int = Query(10, ge=1, le=50),
                           alpha: float = Query(config.DEFAULT_ALPHA, ge=0.0, le=1.0)):
        """Personalised hybrid recommendations. alpha: 1 = collaborative only, 0 = content only."""
        try:
            return svc(request).for_user(user_id, n, alpha)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"User {user_id} not found")

    @app.get("/users/{user_id}/top-rated", response_model=List[UserMovie])
    def user_top_rated(request: Request, user_id: int, n: int = Query(10, ge=1, le=50)):
        """The movies this user rated highest (for showing taste next to the recommendations)."""
        if not svc(request).knows_user(user_id):
            raise HTTPException(status_code=404, detail=f"User {user_id} not found")
        return svc(request).user_top_rated(user_id, n)

    @app.get("/metrics")
    def metrics():
        """Evaluation results written by `python run_evaluation.py`."""
        result = load_metrics()
        if result is None:
            raise HTTPException(status_code=404, detail="No metrics yet. Run: python run_evaluation.py")
        return result

    return app


# Importing this module does not load any data; models are trained when the server starts.
app = create_app()
