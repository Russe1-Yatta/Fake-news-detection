"""utils/metrics.py — shared metric computation."""
import json
import numpy as np
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score
)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "accuracy":  float(accuracy_score(y_true, y_pred)),
        "macro_f1":  float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall":    float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_fake":   float(f1_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "f1_real":   float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
    }


def save_metrics(metrics: dict, path: str):
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[metrics] Saved → {path}")
