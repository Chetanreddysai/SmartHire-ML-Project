"""
streamlit_app.py — SmartHire web portal.

Upload a resume (PDF / DOCX / TXT) and get:
  1. Predicted job category (Model A — Resume Classifier)
  2. Top-N matching jobs ranked by similarity (Recommender — unsupervised)
  3. Fit/shortlisting score for a chosen job (Model B — optional)
  4. Skill-gap report + rule-based mentor answer

Run with:
    streamlit run app/streamlit_app.py
"""
from pathlib import Path
import sys

import streamlit as st
import pandas as pd
import joblib

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.config import (CLASSIFIER_PATH, CLASSIFIER_TFIDF_PATH, LABEL_ENCODER_PATH,
                         JOB_TFIDF_PATH, JOB_TFIDF_MATRIX_PATH, JOB_CORPUS_CLEAN_CSV,
                         FIT_MODEL_PATH, FIT_MODEL_META_PATH)
from src.data.preprocess import clean_text
from src.parsing.resume_parser import extract_resume_text
from src.models.recommender import recommend_jobs
from src.models.skill_gap import skill_gap_report, mentor_answer
from src.features.match_features import build_pair_features, FEATURE_COLUMNS
from src.features.skill_taxonomy import extract_skills
from src.features.text_features import load_vectorizer

st.set_page_config(page_title="SmartHire", page_icon="🧭", layout="wide")


@st.cache_resource
def load_artifacts():
    missing = [p for p in [CLASSIFIER_PATH, CLASSIFIER_TFIDF_PATH, LABEL_ENCODER_PATH,
                            JOB_TFIDF_PATH, JOB_TFIDF_MATRIX_PATH] if not Path(p).exists()]
    if missing:
        return None
    return {
        "classifier": joblib.load(CLASSIFIER_PATH),
        "classifier_tfidf": joblib.load(CLASSIFIER_TFIDF_PATH),
        "label_encoder": joblib.load(LABEL_ENCODER_PATH),
        "fit_model": joblib.load(FIT_MODEL_PATH) if Path(FIT_MODEL_PATH).exists() else None,
        "fit_meta": joblib.load(FIT_MODEL_META_PATH) if Path(FIT_MODEL_META_PATH).exists() else None,
        "job_tfidf": load_vectorizer(JOB_TFIDF_PATH),
    }


def predict_category(artifacts, resume_clean_text):
    vec = artifacts["classifier_tfidf"].transform([resume_clean_text])
    model = artifacts["classifier"]
    le = artifacts["label_encoder"]
    pred = model.predict(vec)[0]
    category = le.inverse_transform([pred])[0]
    top3 = None
    if hasattr(model, "predict_proba"):
        import numpy as np
        probs = model.predict_proba(vec)[0]
        idx = probs.argsort()[::-1][:3]
        top3 = [(le.classes_[i], float(probs[i])) for i in idx]
    return category, top3


def predict_fit(artifacts, resume_clean_text, job_row):
    if artifacts["fit_model"] is None:
        return None
    feats = build_pair_features(
        resume_clean_text, None, job_row["text_clean"], job_row.get("experience"),
        artifacts["job_tfidf"],
    )
    X = pd.DataFrame([feats])[FEATURE_COLUMNS]
    meta = artifacts["fit_meta"]
    if meta and meta.get("uses_scaler") and meta.get("scaler") is not None:
        X = meta["scaler"].transform(X)
    proba = artifacts["fit_model"].predict_proba(X)[0][1]
    return float(proba)


def main():
    st.title("🧭 SmartHire — Resume-to-Job Matching & Career Guidance Engine")
    st.caption("Classical ML (TF-IDF + Logistic Regression / RandomForest / XGBoost + K-Means) — no LLMs.")

    artifacts = load_artifacts()
    if artifacts is None:
        st.error(
            "Model artifacts not found. Please run the training pipeline first:\n\n"
            "```\npython src/data/generate_synthetic_data.py\n"
            "python src/data/preprocess.py\n"
            "python src/models/classifier.py\n"
            "python src/models/recommender.py\n"
            "python src/models/clustering.py\n"
            "python src/models/fit_predictor.py\n```"
        )
        st.stop()

    with st.sidebar:
        st.header("Upload your resume")
        uploaded = st.file_uploader("PDF, DOCX, or TXT", type=["pdf", "docx", "txt"])
        st.markdown("---")
        top_n = st.slider("Number of job matches to show", 3, 20, 10)
        st.markdown("---")
        st.markdown(
            "**Pipeline**\n"
            "1. Resume Classifier (supervised)\n"
            "2. Job Recommender — TF-IDF cosine similarity (unsupervised)\n"
            "3. Fit/Shortlisting Predictor (supervised, optional)\n"
            "4. Skill-Gap Report + rule-based Mentor"
        )

    if uploaded is None:
        st.info("👈 Upload a resume to get started, or try the sample resume below.")
        if st.button("Use a sample resume (Frontend Developer)"):
            st.session_state["sample_text"] = (
                "Frontend Developer with strong skills in ReactJS, NextJS, TypeScript, "
                "JavaScript and HTML. Experience building responsive, accessible web "
                "applications and working with REST APIs. 2 years of experience."
            )
        resume_text = st.session_state.get("sample_text")
        if not resume_text:
            return
    else:
        try:
            resume_text = extract_resume_text(uploaded.name, uploaded.getvalue())
        except ValueError as e:
            st.error(str(e))
            return
        if not resume_text.strip():
            st.warning("Couldn't extract any text from that file — try a different format.")
            return

    with st.expander("Extracted resume text", expanded=False):
        st.text(resume_text[:3000])

    resume_clean = clean_text(resume_text)
    resume_skills = sorted(extract_skills(resume_text))

    col1, col2 = st.columns([1, 1])

    # ---- 1. Category prediction ----
    with col1:
        st.subheader("1️⃣ Predicted Job Category")
        category, top3 = predict_category(artifacts, resume_clean)
        st.success(f"**{category}**")
        if top3:
            st.caption("Top 3 candidate categories with confidence:")
            for cat, prob in top3:
                st.write(f"- {cat}: {prob*100:.1f}%")

    with col2:
        st.subheader("Skills detected in your resume")
        if resume_skills:
            st.write(", ".join(f"`{s}`" for s in resume_skills))
        else:
            st.write("No known skills detected from the taxonomy.")

    st.markdown("---")

    # ---- 2. Job recommendations ----
    st.subheader("2️⃣ Top Matching Jobs")
    recs = recommend_jobs(resume_text, top_n=top_n)
    if recs.empty:
        st.warning("No matching jobs found.")
    else:
        display = recs.copy()
        display["match_score"] = (display["match_score"] * 100).round(1).astype(str) + "%"
        if "salary" in display.columns:
            display["salary"] = display["salary"].apply(lambda x: f"₹{int(x):,}" if pd.notna(x) else "")
        st.dataframe(display, use_container_width=True, hide_index=True)

    st.markdown("---")

    # ---- 3. Fit score + Skill gap for a chosen job ----
    st.subheader("3️⃣ Fit Score & Skill-Gap Report")
    if not recs.empty:
        job_titles = [f"{r.title} @ {r.company} ({r.location})" for r in recs.itertuples()]
        choice_idx = st.selectbox("Choose a job to analyze in detail:", range(len(job_titles)),
                                   format_func=lambda i: job_titles[i])
        chosen_job_id = recs.iloc[choice_idx]["job_id"]
        job_corpus = pd.read_csv(JOB_CORPUS_CLEAN_CSV)
        job_row = job_corpus[job_corpus["job_id"] == chosen_job_id].iloc[0]

        c1, c2 = st.columns([1, 1])
        with c1:
            fit_score = predict_fit(artifacts, resume_clean, job_row)
            if fit_score is not None:
                st.metric("Shortlisting probability", f"{fit_score*100:.1f}%")
                st.progress(min(max(fit_score, 0.0), 1.0))
            else:
                st.info("Fit predictor model not available — run src/models/fit_predictor.py")

        with c2:
            report = skill_gap_report(resume_text, job_row["category"])
            st.write(f"**Match ratio vs. top skills for {job_row['category']}:** {report['match_ratio']*100:.0f}%")
            if report["matched_skills"]:
                st.write("✅ **You have:** " + ", ".join(report["matched_skills"]))
            if report["missing_skills"]:
                st.write("⚠️ **You're missing:** " + ", ".join(report["missing_skills"]))

        st.markdown("##### 🤖 Rule-based Mentor")
        st.info(mentor_answer(resume_text, job_row["category"]))

    st.markdown("---")
    st.caption("SmartHire — built entirely with classical ML (TF-IDF, Logistic Regression, "
               "Random Forest, K-Means, XGBoost). No generative AI is used at inference time.")


if __name__ == "__main__":
    main()
