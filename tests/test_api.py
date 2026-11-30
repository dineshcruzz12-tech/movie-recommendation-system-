import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from api.main import create_app  # noqa: E402


@pytest.fixture(scope="module")
def client(data_dir):
    with TestClient(create_app(data_dir)) as c:      # `with` runs the start-up (model training)
        yield c


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["users"] == 100


def test_search_and_similar(client):
    movies = client.get("/movies", params={"query": "Movie 5 "}).json()
    assert movies and movies[0]["movieId"] == 5
    recs = client.get("/recommend/movie/5", params={"n": 4}).json()
    assert len(recs) == 4 and all("score" in r for r in recs)


def test_user_recommendations_and_404s(client):
    assert len(client.get("/recommend/user/3", params={"n": 6}).json()) == 6
    assert client.get("/recommend/user/99999").status_code == 404
    assert client.get("/recommend/movie/99999").status_code == 404
    assert client.get("/users/99999/top-rated").status_code == 404


def test_popular_and_top_rated(client):
    assert len(client.get("/popular", params={"n": 3}).json()) == 3
    assert len(client.get("/users/3/top-rated", params={"n": 3}).json()) == 3


def test_validation(client):
    assert client.get("/recommend/user/3", params={"alpha": 2}).status_code == 422
