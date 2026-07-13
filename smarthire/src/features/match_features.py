"""
match_features.py — engineer resume<->job pair features for the
shortlisting / fit predictor (Model B).

Features:
  - skill_overlap_ratio : |resume_skills ∩ job_skills| / |job_skills|
  - skill_overlap_count : raw count of overlapping skills
  - experience_diff     : resume_experience - job_required_experience
  - experience_match    : 1 if resume_experience >= job_required_experience else 0
  - education_match     : 1 if any degree token in resume text also appears in job text
  - text_similarity     : cosine similarity between TF-IDF vectors of resume & job text
"""
from pathlib import Path
import sys
import re

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from src.features.skill_taxonomy import extract_skills

EDU_TOKENS = ["b.tech", "btech", "b.e.", "be", "m.tech", "mtech", "mca", "mba",
              "b.sc", "bsc", "m.sc", "msc", "bca", "diploma", "ph.d", "phd"]


def _extract_experience(text: str):
    """Pull the first standalone integer that looks like a 'years of
    experience' number out of free text (used as a fallback when a numeric
    experience field isn't directly available)."""
    if not isinstance(text, str):
        return 0
    match = re.search(r"(\d+)\s*\+?\s*years?", text.lower())
    return int(match.group(1)) if match else 0


def _education_match(resume_text: str, job_text: str) -> int:
    r, j = resume_text.lower(), job_text.lower()
    r_tokens = {t for t in EDU_TOKENS if t in r}
    j_tokens = {t for t in EDU_TOKENS if t in j}
    return int(len(r_tokens & j_tokens) > 0 or len(j_tokens) == 0)


def build_pair_features(resume_text: str, resume_experience, job_text: str,
                         job_experience, tfidf_vectorizer=None) -> dict:
    resume_skills = extract_skills(resume_text)
    job_skills = extract_skills(job_text)

    overlap = resume_skills & job_skills
    skill_overlap_count = len(overlap)
    skill_overlap_ratio = skill_overlap_count / len(job_skills) if job_skills else 0.0

    r_exp = resume_experience if resume_experience is not None else _extract_experience(resume_text)
    j_exp = job_experience if job_experience is not None else _extract_experience(job_text)
    experience_diff = (r_exp or 0) - (j_exp or 0)
    experience_match = int((r_exp or 0) >= (j_exp or 0))

    education_match = _education_match(resume_text, job_text)

    text_similarity = 0.0
    if tfidf_vectorizer is not None:
        vecs = tfidf_vectorizer.transform([resume_text, job_text])
        text_similarity = float(cosine_similarity(vecs[0], vecs[1])[0][0])

    return {
        "skill_overlap_ratio": skill_overlap_ratio,
        "skill_overlap_count": skill_overlap_count,
        "experience_diff": experience_diff,
        "experience_match": experience_match,
        "education_match": education_match,
        "text_similarity": text_similarity,
    }


FEATURE_COLUMNS = [
    "skill_overlap_ratio", "skill_overlap_count", "experience_diff",
    "experience_match", "education_match", "text_similarity",
]
