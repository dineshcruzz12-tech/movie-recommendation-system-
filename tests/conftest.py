import pytest

from recommender.service import RecommenderService
from tests.synthetic import make_dataset


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
    return make_dataset(tmp_path_factory.mktemp("movielens"))


@pytest.fixture(scope="session")
def service(data_dir):
    return RecommenderService(data_dir, n_factors=10)
