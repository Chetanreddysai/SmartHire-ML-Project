"""
salary_predictor.py — OPTIONAL regression model: estimate salary from job
features (experience, category, skill count). Good practice for regression
metrics (MAE, RMSE, R²), as called out in the project brief.

Run directly:
    python src/models/salary_predictor.py
"""
from pathlib import Path
import sys
import json

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from src.config import JOB_CORPUS_CLEAN_CSV, MODELS_DIR, FIGURES_DIR, RANDOM_STATE
from src.evaluate import regression_metrics
from src.features.skill_taxonomy import extract_skills

SALARY_MODEL_PATH = MODELS_DIR / "salary_predictor.pkl"


def build_features():
    jobs = pd.read_csv(JOB_CORPUS_CLEAN_CSV)
    jobs["skill_count"] = jobs["text_clean"].fillna("").apply(lambda t: len(extract_skills(t)))
    return jobs


def train_and_evaluate():
    jobs = build_features()
    X = jobs[["category", "location", "experience", "skill_count"]]
    y = jobs["salary"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)

    preprocess = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["category", "location"]),
    ], remainder="passthrough")

    model = Pipeline([
        ("prep", preprocess),
        ("reg", GradientBoostingRegressor(random_state=RANDOM_STATE)),
    ])
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    metrics = regression_metrics(y_test, preds)
    print("Salary predictor metrics:", metrics)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_test, preds, alpha=0.4, s=15)
    lims = [min(y_test.min(), preds.min()), max(y_test.max(), preds.max())]
    ax.plot(lims, lims, "r--")
    ax.set_xlabel("Actual salary")
    ax.set_ylabel("Predicted salary")
    ax.set_title("Salary Predictor — Actual vs Predicted")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "salary_predictor_actual_vs_pred.png", dpi=150)
    plt.close(fig)

    joblib.dump(model, SALARY_MODEL_PATH)
    with open(FIGURES_DIR / "salary_predictor_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved model -> {SALARY_MODEL_PATH}")
    return model, metrics


if __name__ == "__main__":
    train_and_evaluate()
