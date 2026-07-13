"""
skill_gap.py — INSIGHT module: CV preparation / skill-gap report.

Given a resume and either (a) a specific job or (b) a target category/cluster,
this compares the candidate's extracted skills against the skills most
in-demand for that role and reports what's present vs. missing.

This is also what powers the rule-based "mentor" stretch goal: answering
"What skills am I missing for X?" using this module's output — no LLM
required.
"""
from pathlib import Path
import sys
from collections import Counter

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from src.config import JOB_CORPUS_CLEAN_CSV
from src.features.skill_taxonomy import extract_skills, SKILLS_BY_CATEGORY


def top_skills_for_category(category: str, top_n: int = 10) -> list:
    """Most frequently required skills for a category, straight from the
    canonical taxonomy (works even before jobs are loaded)."""
    return SKILLS_BY_CATEGORY.get(category, [])[:top_n]


def top_skills_for_category_from_corpus(category: str, top_n: int = 10) -> list:
    """Data-driven version: counts skill mentions across all job postings in
    that category within the actual job corpus (more accurate once real data
    is loaded, since it reflects true market demand rather than the fixed
    taxonomy list)."""
    jobs = pd.read_csv(JOB_CORPUS_CLEAN_CSV)
    subset = jobs[jobs["category"] == category]
    counter = Counter()
    for text in subset["text_clean"].fillna(""):
        counter.update(extract_skills(text))
    return [s for s, _ in counter.most_common(top_n)]


def skill_gap_report(resume_text_raw: str, target_category: str, top_n: int = 10) -> dict:
    """Returns a dict with: matched_skills, missing_skills, extra_skills,
    match_ratio — comparing the resume against the target category's most
    in-demand skills."""
    resume_skills = extract_skills(resume_text_raw)

    demand_skills = top_skills_for_category_from_corpus(target_category, top_n)
    if not demand_skills:
        demand_skills = top_skills_for_category(target_category, top_n)
    demand_set = set(demand_skills)

    matched = sorted(resume_skills & demand_set)
    missing = sorted(demand_set - resume_skills)
    extra = sorted(resume_skills - demand_set)
    match_ratio = len(matched) / len(demand_set) if demand_set else 0.0

    return {
        "target_category": target_category,
        "in_demand_skills": demand_skills,
        "matched_skills": matched,
        "missing_skills": missing,
        "extra_skills": extra,
        "match_ratio": round(match_ratio, 3),
    }


def mentor_answer(resume_text_raw: str, target_category: str) -> str:
    """Rule-based 'mentor' response (stretch goal) — no LLM, purely driven by
    the skill-gap report."""
    report = skill_gap_report(resume_text_raw, target_category)
    if not report["missing_skills"]:
        return (f"Your resume already covers the key skills expected for "
                f"{target_category}. You're in good shape — consider adding a project "
                f"or certification to strengthen your profile further.")
    missing_str = ", ".join(report["missing_skills"])
    return (f"For {target_category}, you're missing: {missing_str}. "
            f"You currently match {int(report['match_ratio']*100)}% of the most in-demand skills "
            f"for this role. Focus on {report['missing_skills'][0]} first — it's one of the "
            f"top requirements employers list for this category.")


if __name__ == "__main__":
    sample_resume = (
        "Frontend Developer with strong skills in ReactJS, NextJS, TypeScript, "
        "JavaScript and HTML."
    )
    report = skill_gap_report(sample_resume, "Web Designing")
    print(report)
    print()
    print(mentor_answer(sample_resume, "Web Designing"))
