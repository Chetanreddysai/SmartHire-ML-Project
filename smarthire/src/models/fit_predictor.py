"""
fit_predictor.py — Model B (OPTIONAL, supervised): Shortlisting / Fit Predictor

Builds a labelled resume<->job PAIR dataset (positive pairs = resume matched
with a job from its own category with decent skill overlap; negative pairs =
resume matched with a random job from a different category), engineers
match features (skill overlap, experience match, education match, text
similarity), and trains Logistic Regression vs XGBoost, comparing metrics.

Run directly:
    python src/models/fit_predictor.py
"""
from pathlib import Path
import sys
import json

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, roc_curve, confusion_matrix)
from xgboost import XGBClassifier

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from src.config import (RESUME_CLEAN_CSV, JOB_CORPUS_CLEAN_CSV, JOB_TFIDF_PATH,
                         FIT_PAIRS_CSV, FIT_MODEL_PATH, FIT_MODEL_META_PATH,
                         FIGURES_DIR, RANDOM_STATE)
from src.features.match_features import build_pair_features, FEATURE_COLUMNS
from src.features.text_features import load_vectorizer

rng = np.random.RandomState(RANDOM_STATE)


def build_pairs_dataset(n_pos_per_resume=1, n_neg_per_resume=1) -> pd.DataFrame:
    resumes = pd.read_csv(RESUME_CLEAN_CSV)
    jobs = pd.read_csv(JOB_CORPUS_CLEAN_CSV)
    tfidf = load_vectorizer(JOB_TFIDF_PATH)

    rows = []
    for _, r in resumes.iterrows():
        same_cat_jobs = jobs[jobs["category"] == r["Category"]]
        other_cat_jobs = jobs[jobs["category"] != r["Category"]]
        if same_cat_jobs.empty or other_cat_jobs.empty:
            continue

        # Positive pairs: resume + job from same category
        pos_jobs = same_cat_jobs.sample(min(n_pos_per_resume, len(same_cat_jobs)), random_state=RANDOM_STATE)
        for _, j in pos_jobs.iterrows():
            feats = build_pair_features(r["Resume_clean"], None, j["text_clean"], j["experience"], tfidf)
            feats.update({"resume_category": r["Category"], "job_category": j["category"], "label": 1})
            rows.append(feats)

        # Negative pairs: resume + job from a different category
        neg_jobs = other_cat_jobs.sample(min(n_neg_per_resume, len(other_cat_jobs)), random_state=RANDOM_STATE)
        for _, j in neg_jobs.iterrows():
            feats = build_pair_features(r["Resume_clean"], None, j["text_clean"], j["experience"], tfidf)
            feats.update({"resume_category": r["Category"], "job_category": j["category"], "label": 0})
            rows.append(feats)

    df = pd.DataFrame(rows)
    df.to_csv(FIT_PAIRS_CSV, index=False)
    print(f"Built {len(df)} resume-job pairs -> {FIT_PAIRS_CSV} "
          f"(positives={int(df['label'].sum())}, negatives={int((df['label']==0).sum())})")
    return df


def train_and_evaluate():
    if FIT_PAIRS_CSV.exists():
        df = pd.read_csv(FIT_PAIRS_CSV)
    else:
        df = build_pairs_dataset()

    X = df[FEATURE_COLUMNS]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    log_reg = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE, class_weight="balanced")
    log_reg.fit(X_train_s, y_train)

    xgb = XGBClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.08,
        eval_metric="logloss", random_state=RANDOM_STATE,
    )
    xgb.fit(X_train, y_train)

    results = {}
    for name, model, Xte in [("LogisticRegression", log_reg, X_test_s), ("XGBoost", xgb, X_test)]:
        preds = model.predict(Xte)
        proba = model.predict_proba(Xte)[:, 1]
        results[name] = {
            "accuracy": accuracy_score(y_test, preds),
            "precision": precision_score(y_test, preds, zero_division=0),
            "recall": recall_score(y_test, preds, zero_division=0),
            "f1": f1_score(y_test, preds, zero_division=0),
            "roc_auc": roc_auc_score(y_test, proba),
        }
        print(f"{name:20s} | " + "  ".join(f"{k}={v:.4f}" for k, v in results[name].items()))

    best_name = max(results, key=lambda k: results[k]["roc_auc"])
    best_model = xgb if best_name == "XGBoost" else log_reg
    print(f"\nBest model: {best_name}")

    # ROC curve comparison plot
    fig, ax = plt.subplots(figsize=(6, 5.5))
    for name, model, Xte in [("LogisticRegression", log_reg, X_test_s), ("XGBoost", xgb, X_test)]:
        proba = model.predict_proba(Xte)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, proba)
        ax.plot(fpr, tpr, label=f"{name} (AUC={results[name]['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Fit Predictor — ROC Curve Comparison")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fit_predictor_roc.png", dpi=150)
    plt.close(fig)

    # Feature importance (XGBoost)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    importances = xgb.feature_importances_
    order = np.argsort(importances)
    ax.barh(np.array(FEATURE_COLUMNS)[order], importances[order], color="teal")
    ax.set_title("XGBoost Feature Importance — Fit Predictor")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fit_predictor_feature_importance.png", dpi=150)
    plt.close(fig)

    joblib.dump(best_model, FIT_MODEL_PATH)
    meta = {"model_name": best_name, "uses_scaler": best_name == "LogisticRegression",
            "feature_columns": FEATURE_COLUMNS, "results": results}
    joblib.dump({"scaler": scaler if best_name == "LogisticRegression" else None, **meta}, FIT_MODEL_META_PATH)

    with open(FIGURES_DIR / "fit_predictor_metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved fit predictor -> {FIT_MODEL_PATH}")
    print(f"Saved metadata -> {FIT_MODEL_META_PATH}")
    return best_model, results


if __name__ == "__main__":
    train_and_evaluate()
