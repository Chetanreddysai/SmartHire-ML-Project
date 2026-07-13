"""
evaluate.py — shared metric helpers used across the project, so every model
module reports results in a consistent format.
"""
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                              roc_auc_score, silhouette_score,
                              mean_absolute_error, mean_squared_error, r2_score)
import numpy as np


def classification_metrics(y_true, y_pred, y_proba=None, average="weighted"):
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average=average, zero_division=0
    )
    metrics = {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1}
    if y_proba is not None:
        try:
            metrics["roc_auc"] = roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro")
        except ValueError:
            pass
    return metrics


def clustering_metrics(X, labels, sample_size=2000, random_state=42):
    return {
        "silhouette_score": silhouette_score(X, labels, sample_size=min(sample_size, X.shape[0]),
                                              random_state=random_state)
    }


def regression_metrics(y_true, y_pred):
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": r2_score(y_true, y_pred),
    }
