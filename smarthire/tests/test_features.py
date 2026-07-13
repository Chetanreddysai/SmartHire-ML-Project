"""
test_features.py — basic unit tests for the feature engineering utilities.
Run with: pytest tests/
"""
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.data.preprocess import clean_text
from src.features.skill_taxonomy import extract_skills
from src.features.match_features import build_pair_features, FEATURE_COLUMNS


def test_clean_text_lowercases_and_strips_punctuation():
    out = clean_text("Python Developer!! Skilled in SQL, Django & REST APIs.")
    assert out == out.lower()
    assert "!!" not in out
    assert "django" in out


def test_clean_text_handles_non_string():
    assert clean_text(None) == ""
    assert clean_text(123) == ""


def test_extract_skills_finds_known_skills():
    text = "Experience with Python, Django, Flask and SQL."
    skills = extract_skills(text)
    assert "python" in skills
    assert "django" in skills
    assert "flask" in skills
    assert "sql" in skills


def test_extract_skills_no_false_positive_java_in_javascript():
    text = "Frontend developer skilled in JavaScript, ReactJS and HTML."
    skills = extract_skills(text)
    # "java" must NOT be falsely detected just because it's a substring of "javascript"
    assert "java" not in skills
    # "javascript" itself IS a real taxonomy skill, so it should correctly be found
    assert "javascript" in skills
    assert "html" in skills


def test_build_pair_features_returns_expected_columns():
    feats = build_pair_features(
        resume_text="python django flask sql experienced developer",
        resume_experience=3,
        job_text="looking for python django developer with sql skills",
        job_experience=2,
        tfidf_vectorizer=None,
    )
    assert set(feats.keys()) == set(FEATURE_COLUMNS)
    assert feats["skill_overlap_count"] >= 3
    assert feats["experience_match"] == 1


def test_build_pair_features_experience_mismatch():
    feats = build_pair_features(
        resume_text="fresher with basic python knowledge",
        resume_experience=0,
        job_text="senior python developer required 5 years experience",
        job_experience=5,
        tfidf_vectorizer=None,
    )
    assert feats["experience_match"] == 0
    assert feats["experience_diff"] == -5


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-v"]))
