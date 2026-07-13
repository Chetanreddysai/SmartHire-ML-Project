"""
recommender.py — CORE ENGINE: content-based job recommendation (UNSUPERVISED)

Vectorizes the full job corpus with TF-IDF, then for any resume computes
cosine similarity against every job and returns the Top-N ranked matches.

Run directly:
    python src/models/recommender.py
"""
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from src.config import (JOB_CORPUS_CLEAN_CSV, JOB_TFIDF_PATH, JOB_TFIDF_MATRIX_PATH,
                         TOP_N_RECOMMENDATIONS, FIGURES_DIR)
from src.features.text_features import fit_transform, save_vectorizer, load_vectorizer
from src.data.preprocess import clean_text


def load_job_corpus() -> pd.DataFrame:
    if not JOB_CORPUS_CLEAN_CSV.exists():
        from src.data.preprocess import run as preprocess_run
        preprocess_run()
    return pd.read_csv(JOB_CORPUS_CLEAN_CSV)


def build_job_vector_space():
    jobs = load_job_corpus()
    jobs["text_clean"] = jobs["text_clean"].fillna("")
    vectorizer, matrix = fit_transform(jobs["text_clean"])
    save_vectorizer(vectorizer, JOB_TFIDF_PATH)
    joblib.dump(matrix, JOB_TFIDF_MATRIX_PATH)
    jobs.to_csv(JOB_CORPUS_CLEAN_CSV, index=False)
    print(f"Built job TF-IDF space: {matrix.shape[0]} jobs x {matrix.shape[1]} features")
    print(f"Saved vectorizer -> {JOB_TFIDF_PATH}")
    print(f"Saved job matrix -> {JOB_TFIDF_MATRIX_PATH}")
    return vectorizer, matrix, jobs


def recommend_jobs(resume_text_raw: str, top_n: int = TOP_N_RECOMMENDATIONS) -> pd.DataFrame:
    """Given raw resume text, return the top_n matching jobs with similarity scores."""
    vectorizer = load_vectorizer(JOB_TFIDF_PATH)
    matrix = joblib.load(JOB_TFIDF_MATRIX_PATH)
    jobs = pd.read_csv(JOB_CORPUS_CLEAN_CSV)

    cleaned = clean_text(resume_text_raw)
    resume_vec = vectorizer.transform([cleaned])
    sims = cosine_similarity(resume_vec, matrix).flatten()

    jobs = jobs.copy()
    jobs["match_score"] = sims
    top_jobs = jobs.sort_values("match_score", ascending=False).head(top_n)
    cols = ["job_id", "title", "company", "location", "category", "skills",
            "experience", "salary", "match_score"]
    cols = [c for c in cols if c in top_jobs.columns]
    return top_jobs[cols].reset_index(drop=True)


def precision_at_k(k: int = 5, sample_size: int = 60, seed: int = 42) -> float:
    """Sanity-check metric: sample resumes with known category labels, recommend
    jobs, and measure what fraction of the top-K recommended jobs belong to the
    SAME category as the resume. This is a reasonable proxy for Precision@K
    since we don't have explicit click/apply labels."""
    from src.config import RESUME_CLEAN_CSV
    rng = np.random.RandomState(seed)
    resumes = pd.read_csv(RESUME_CLEAN_CSV)
    sample = resumes.sample(min(sample_size, len(resumes)), random_state=seed)

    vectorizer = load_vectorizer(JOB_TFIDF_PATH)
    matrix = joblib.load(JOB_TFIDF_MATRIX_PATH)
    jobs = pd.read_csv(JOB_CORPUS_CLEAN_CSV)

    hits, total = 0, 0
    for _, row in sample.iterrows():
        vec = vectorizer.transform([row["Resume_clean"]])
        sims = cosine_similarity(vec, matrix).flatten()
        top_idx = np.argsort(sims)[::-1][:k]
        top_categories = jobs.iloc[top_idx]["category"].tolist()
        hits += sum(1 for c in top_categories if c == row["Category"])
        total += k
    return hits / total if total else 0.0


if __name__ == "__main__":
    vectorizer, matrix, jobs = build_job_vector_space()

    sample_resume = (
        "Frontend Developer with strong skills in ReactJS, NextJS, TypeScript, "
        "JavaScript and HTML. Experience building responsive, accessible web "
        "applications and working with REST APIs."
    )
    print("\nSample recommendation for a Frontend/React-style resume:")
    print(recommend_jobs(sample_resume, top_n=5).to_string(index=False))

    p_at_5 = precision_at_k(k=5)
    print(f"\nPrecision@5 (category-match proxy) over sampled resumes: {p_at_5:.3f}")

    with open(FIGURES_DIR / "recommender_precision_at_k.txt", "w") as f:
        f.write(f"Precision@5 (category-match proxy): {p_at_5:.3f}\n")
