"""
classifier.py — Model A: Resume Category Classifier (SUPERVISED)

Pipeline: clean resume text -> TF-IDF -> {Logistic Regression, Random Forest,
Linear SVM} -> pick the best model on held-out accuracy/F1 -> save artifacts.

Run directly:
    python src/models/classifier.py
"""
from pathlib import Path
import sys
import json

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                              classification_report, confusion_matrix, roc_auc_score)
from sklearn.preprocessing import label_binarize

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from src.config import (RESUME_CLEAN_CSV, CLASSIFIER_PATH, CLASSIFIER_TFIDF_PATH,
                         LABEL_ENCODER_PATH, FIGURES_DIR, RANDOM_STATE)
from src.features.text_features import fit_transform, save_vectorizer


def load_clean_resumes() -> pd.DataFrame:
    if not RESUME_CLEAN_CSV.exists():
        from src.data.preprocess import run as preprocess_run
        preprocess_run()
    return pd.read_csv(RESUME_CLEAN_CSV)


def train_and_evaluate():
    df = load_clean_resumes()
    df = df.dropna(subset=["Resume_clean", "Category"])

    le = LabelEncoder()
    y = le.fit_transform(df["Category"])

    vectorizer, X = fit_transform(df["Resume_clean"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    candidates = {
        "LogisticRegression": LogisticRegression(max_iter=2000, C=5.0, random_state=RANDOM_STATE),
        "RandomForest": RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
        "LinearSVC": CalibratedClassifierCV(LinearSVC(random_state=RANDOM_STATE, max_iter=5000), cv=3),
    }

    results = {}
    fitted_models = {}
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        precision, recall, f1, _ = precision_recall_fscore_support(y_test, preds, average="weighted", zero_division=0)
        results[name] = {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1}
        fitted_models[name] = model
        print(f"{name:20s} | acc={acc:.4f}  precision={precision:.4f}  recall={recall:.4f}  f1={f1:.4f}")

    best_name = max(results, key=lambda k: results[k]["f1"])
    best_model = fitted_models[best_name]
    print(f"\nBest model: {best_name}")

    preds = best_model.predict(X_test)
    report = classification_report(y_test, preds, target_names=le.classes_, zero_division=0)
    print(report)

    # ROC-AUC (macro, one-vs-rest) if the model supports predict_proba
    roc_auc = None
    if hasattr(best_model, "predict_proba"):
        y_test_bin = label_binarize(y_test, classes=list(range(len(le.classes_))))
        proba = best_model.predict_proba(X_test)
        try:
            roc_auc = roc_auc_score(y_test_bin, proba, average="macro", multi_class="ovr")
            print(f"Macro ROC-AUC (OvR): {roc_auc:.4f}")
        except ValueError:
            pass

    # Confusion matrix figure
    cm = confusion_matrix(y_test, preds)
    fig, ax = plt.subplots(figsize=(11, 10))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(le.classes_)))
    ax.set_yticks(range(len(le.classes_)))
    ax.set_xticklabels(le.classes_, rotation=90, fontsize=7)
    ax.set_yticklabels(le.classes_, fontsize=7)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {best_name} (Resume Category Classifier)")
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "classifier_confusion_matrix.png", dpi=150)
    plt.close(fig)

    # Bar chart comparing candidate models
    fig, ax = plt.subplots(figsize=(7, 4.5))
    names = list(results.keys())
    f1s = [results[n]["f1"] for n in names]
    accs = [results[n]["accuracy"] for n in names]
    x = np.arange(len(names))
    ax.bar(x - 0.17, accs, width=0.34, label="Accuracy")
    ax.bar(x + 0.17, f1s, width=0.34, label="Weighted F1")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1)
    ax.set_title("Resume Classifier — Model Comparison")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "classifier_model_comparison.png", dpi=150)
    plt.close(fig)

    # Persist artifacts
    joblib.dump(best_model, CLASSIFIER_PATH)
    save_vectorizer(vectorizer, CLASSIFIER_TFIDF_PATH)
    joblib.dump(le, LABEL_ENCODER_PATH)

    metrics_summary = {
        "best_model": best_name,
        "results": results,
        "roc_auc_macro_ovr": roc_auc,
    }
    with open(FIGURES_DIR / "classifier_metrics.json", "w") as f:
        json.dump(metrics_summary, f, indent=2)

    print(f"\nSaved model -> {CLASSIFIER_PATH}")
    print(f"Saved vectorizer -> {CLASSIFIER_TFIDF_PATH}")
    print(f"Saved label encoder -> {LABEL_ENCODER_PATH}")
    print(f"Saved figures -> {FIGURES_DIR}")

    return best_model, vectorizer, le, metrics_summary


def predict_category(resume_text_clean: str):
    model = joblib.load(CLASSIFIER_PATH)
    vectorizer = joblib.load(CLASSIFIER_TFIDF_PATH)
    le = joblib.load(LABEL_ENCODER_PATH)
    X = vectorizer.transform([resume_text_clean])
    pred = model.predict(X)[0]
    category = le.inverse_transform([pred])[0]
    proba = None
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[0]
        top_idx = np.argsort(probs)[::-1][:3]
        proba = [(le.classes_[i], float(probs[i])) for i in top_idx]
    return category, proba


if __name__ == "__main__":
    train_and_evaluate()
