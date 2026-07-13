"""
text_features.py — thin wrapper around scikit-learn's TfidfVectorizer so the
classifier, recommender and clustering modules all vectorize text the same
way (same n-gram range, same max_features, same fit convention).
"""
from pathlib import Path
import sys

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from src.config import TFIDF_MAX_FEATURES


def build_tfidf_vectorizer(max_features: int = TFIDF_MAX_FEATURES) -> TfidfVectorizer:
    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=2,
    )


def fit_transform(texts, max_features: int = TFIDF_MAX_FEATURES):
    vectorizer = build_tfidf_vectorizer(max_features)
    matrix = vectorizer.fit_transform(texts)
    return vectorizer, matrix


def save_vectorizer(vectorizer, path):
    joblib.dump(vectorizer, path)


def load_vectorizer(path):
    return joblib.load(path)
