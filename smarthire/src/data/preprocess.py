"""
preprocess.py — text cleaning + building the unified job corpus.

Text cleaning is dependency-light (no NLTK corpus downloads, which need
internet access) — it uses regex + scikit-learn's built-in English stopword
list, which is sufficient for TF-IDF based pipelines.
"""
import re
from pathlib import Path
import sys

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from src.config import (RESUME_CLEAN_CSV, JOB_CORPUS_CSV, JOB_CORPUS_CLEAN_CSV)
from src.data.load_data import load_resumes, load_job_datasets

URL_RE = re.compile(r"http\S+|www\.\S+")
NON_ALPHA_RE = re.compile(r"[^a-z0-9\s\+\#\.]")
MULTI_SPACE_RE = re.compile(r"\s+")

# Keep a couple of tokens that TF-IDF-style skill matching relies on and that
# generic stopword lists would otherwise leave untouched (e.g. "c#", "c++").
_STOPWORDS = ENGLISH_STOP_WORDS


def clean_text(text: str) -> str:
    """Lowercase, strip URLs/punctuation noise, remove stopwords."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = URL_RE.sub(" ", text)
    text = NON_ALPHA_RE.sub(" ", text)
    text = MULTI_SPACE_RE.sub(" ", text).strip()
    tokens = [t for t in text.split() if t not in _STOPWORDS and len(t) > 1]
    return " ".join(tokens)


def build_job_corpus(job_frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Merge multiple job-source DataFrames into one clean corpus with a
    consistent schema: title, company, location, skills, description,
    experience, salary, category (if present)."""
    common_cols = ["job_id", "title", "company", "location", "skills",
                    "description", "experience", "salary", "category"]
    cleaned_frames = []
    next_id = 0
    for df in job_frames:
        df = df.copy()
        for col in common_cols:
            if col not in df.columns:
                df[col] = None
        if df["job_id"].isna().all():
            df["job_id"] = range(next_id, next_id + len(df))
        next_id = int(df["job_id"].max()) + 1
        cleaned_frames.append(df[common_cols])
    corpus = pd.concat(cleaned_frames, ignore_index=True)
    corpus = corpus.drop_duplicates(subset=["title", "company", "description"]).reset_index(drop=True)
    corpus["job_id"] = range(len(corpus))
    return corpus


def run():
    # --- resumes ---
    resumes = load_resumes()
    resumes["Resume_clean"] = resumes["Resume"].apply(clean_text)
    resumes.to_csv(RESUME_CLEAN_CSV, index=False)
    print(f"Saved cleaned resumes -> {RESUME_CLEAN_CSV} ({len(resumes)} rows)")

    # --- jobs ---
    job_frames = load_job_datasets()
    corpus = build_job_corpus(job_frames)
    corpus.to_csv(JOB_CORPUS_CSV, index=False)

    corpus["text_for_match"] = (
        corpus["title"].fillna("") + " " +
        corpus["skills"].fillna("") + " " +
        corpus["description"].fillna("")
    )
    corpus["text_clean"] = corpus["text_for_match"].apply(clean_text)
    corpus.to_csv(JOB_CORPUS_CLEAN_CSV, index=False)
    print(f"Saved merged + cleaned job corpus -> {JOB_CORPUS_CLEAN_CSV} ({len(corpus)} rows)")

    return resumes, corpus


if __name__ == "__main__":
    run()
