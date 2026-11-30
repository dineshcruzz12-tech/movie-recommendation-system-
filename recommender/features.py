"""Module 3 - Feature Extraction: TF-IDF vectors from movie genres and tags."""
from typing import Tuple

from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

from . import config


def build_tfidf(texts, max_features: int = config.TFIDF_MAX_FEATURES) -> Tuple[TfidfVectorizer, csr_matrix]:
    """Fit a TF-IDF vectorizer. Rows of the result are L2-normalised, so the dot
    product of two rows equals their cosine similarity."""
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=max_features,
        sublinear_tf=True,
    )
    matrix = vectorizer.fit_transform(texts)
    return vectorizer, matrix.tocsr()
