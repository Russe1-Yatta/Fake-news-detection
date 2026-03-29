"""
eval.py
Full evaluation suite:
  - Loads best checkpoints for all models
  - Generates confusion matrices, ROC curves, PR curves
  - Performs error / slice analysis (by article length, source)
  - Calibration reliability diagram
  - Compares: LR baseline vs Text-CNN vs DistilBERT vs DistilBERT+RL

Usage:
    python src/eval.py
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import (
    confusion_matrix, roc_curve, auc,
    precision_recall_curve, CalibrationDisplay
)

sys.path.insert(0, os.path.dirname(__file__))

import torch
from data_pipeline import get_dataloaders, set_seed
from models.textcnn import build_textcnn
from models.distilbert_clf import build_distilbert
from utils.metrics import compute_metrics, save_metrics
from rl_agent import load_agent, predict_with_rl

DEVICE   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LOG_DIR  = "experiments/logs"
RES_DIR  = "experiments/results"
os.makedirs(RES_DIR, exist_ok=True)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _get_bert_probs(model, loader):
    model.eval()
    probs, labels = [], []
    with torch.no_grad():
        for batch in loader:
            ids   = batch["input_ids"].to(DEVICE)
            masks = batch["attention_mask"].to(DEVICE)
            logits = model(ids, masks)
            p = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            probs.extend(p)
            labels.extend(batch["labels"].numpy())
    return np.array(probs), np.array(labels)


def _get_cnn_probs(model, loader):
    model.eval()
    probs, labels = [], []
    with torch.no_grad():
        for batch in loader:
            ids    = batch["input_ids"].to(DEVICE)
            logits = model(ids)
            p = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            probs.extend(p)
            labels.extend(batch["labels"].numpy())
    return np.array(probs), np.array(labels)


# ── 1. Model comparison table ─────────────────────────────────────────────────

def compare_models(tfidf_data, cnn_loaders, bert_loaders, vocab_size):
    print("\n[eval] ── Model comparison ──")
    rows = []

    # Load saved baselines
    baseline_path = os.path.join(RES_DIR, "baseline_results.json")
    if os.path.exists(baseline_path):
        with open(baseline_path) as f:
            bl = json.load(f)
        for name, splits in bl.items():
            m = splits["test"]
            rows.append({
                "Model":     name.replace("_", " ").title(),
                "Accuracy":  round(m["accuracy"],  4),
                "Macro-F1":  round(m["macro_f1"],  4),
                "Precision": round(m["precision"], 4),
                "Recall":    round(m["recall"],    4),
            })

    # Text-CNN
    cnn_ckpt = os.path.join(LOG_DIR, "textcnn_best.pt")
    if os.path.exists(cnn_ckpt):
        model = build_textcnn(vocab_size).to(DEVICE)
        model.load_state_dict(torch.load(cnn_ckpt, map_location=DEVICE))
        _, _, test_loader = cnn_loaders
        probs, labels = _get_cnn_probs(model, test_loader)
        preds = (probs >= 0.5).astype(int)
        m = compute_metrics(labels, preds)
        rows.append({
            "Model":     "Text-CNN",
            "Accuracy":  round(m["accuracy"],  4),
            "Macro-F1":  round(m["macro_f1"],  4),
            "Precision": round(m["precision"], 4),
            "Recall":    round(m["recall"],    4),
        })

    # DistilBERT
    bert_ckpt = os.path.join(LOG_DIR, "distilbert_best.pt")
    bert_probs_test, bert_labels_test = None, None
    if os.path.exists(bert_ckpt):
        model = build_distilbert().to(DEVICE)
        model.load_state_dict(torch.load(bert_ckpt, map_location=DEVICE))
        _, _, test_loader = bert_loaders
        bert_probs_test, bert_labels_test = _get_bert_probs(model, test_loader)
        preds = (bert_probs_test >= 0.5).astype(int)
        m = compute_metrics(bert_labels_test, preds)
        rows.append({
            "Model":     "DistilBERT",
            "Accuracy":  round(m["accuracy"],  4),
            "Macro-F1":  round(m["macro_f1"],  4),
            "Precision": round(m["precision"], 4),
            "Recall":    round(m["recall"],    4),
        })

        # DistilBERT + RL
        rl_thresh_path = os.path.join(RES_DIR, "rl_thresholds.json")
        if os.path.exists(rl_thresh_path):
            agent = load_agent(RES_DIR)
            with open(rl_thresh_path) as f:
                rl_data = json.load(f)
            thresholds = np.array(rl_data["thresholds"])
            rl_preds = predict_with_rl(bert_probs_test, agent, thresholds)
            m = compute_metrics(bert_labels_test, rl_preds)
            rows.append({
                "Model":     "DistilBERT + RL",
                "Accuracy":  round(m["accuracy"],  4),
                "Macro-F1":  round(m["macro_f1"],  4),
                "Precision": round(m["precision"], 4),
                "Recall":    round(m["recall"],    4),
            })

    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv(os.path.join(RES_DIR, "model_comparison.csv"), index=False)
    return df, bert_probs_test, bert_labels_test


# ── 2. Confusion matrix ───────────────────────────────────────────────────────

def plot_confusion_matrix(labels, preds, model_name, save_dir=RES_DIR):
    cm = confusion_matrix(labels, preds)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Fake", "Real"]); ax.set_yticklabels(["Fake", "Real"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"Confusion matrix — {model_name}")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black",
                    fontsize=14)
    plt.colorbar(im)
    plt.tight_layout()
    path = os.path.join(save_dir, f"confusion_{model_name.replace(' ', '_')}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[eval] Confusion matrix → {path}")


# ── 3. ROC + PR curves ────────────────────────────────────────────────────────

def plot_roc_pr(labels, probs_dict, save_dir=RES_DIR):
    """Plot ROC and PR curves for multiple models."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    colors = ["#534AB7", "#0F6E56", "#D85A30", "#BA7517"]

    for (name, probs), color in zip(probs_dict.items(), colors):
        # ROC
        fpr, tpr, _ = roc_curve(labels, probs)
        roc_auc = auc(fpr, tpr)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={roc_auc:.3f})", color=color)

        # PR
        precision, recall, _ = precision_recall_curve(labels, probs)
        pr_auc = auc(recall, precision)
        axes[1].plot(recall, precision, label=f"{name} (AUC={pr_auc:.3f})", color=color)

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[0].set_xlabel("FPR"); axes[0].set_ylabel("TPR")
    axes[0].set_title("ROC curves"); axes[0].legend(fontsize=8)

    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
    axes[1].set_title("PR curves"); axes[1].legend(fontsize=8)

    plt.tight_layout()
    path = os.path.join(save_dir, "roc_pr_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[eval] ROC/PR curves → {path}")


# ── 4. Calibration reliability diagram ───────────────────────────────────────

def plot_calibration(labels, probs, model_name, save_dir=RES_DIR):
    fig, ax = plt.subplots(figsize=(5, 5))
    CalibrationDisplay.from_predictions(
        labels, probs, n_bins=10, ax=ax, name=model_name
    )
    ax.set_title(f"Calibration — {model_name}")
    plt.tight_layout()
    path = os.path.join(save_dir, f"calibration_{model_name.replace(' ', '_')}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[eval] Calibration plot → {path}")


# ── 5. Error / slice analysis ─────────────────────────────────────────────────

def error_analysis(test_df, labels, probs, save_dir=RES_DIR):
    """
    Slice performance by:
      - Article length (short/medium/long)
      - Confidence level (low/medium/high)
    """
    preds = (probs >= 0.5).astype(int)
    df = test_df.copy().reset_index(drop=True)
    df["label"]      = labels
    df["pred"]       = preds
    df["prob"]       = probs
    df["correct"]    = (df["pred"] == df["label"]).astype(int)
    df["text_len"]   = df["combined"].str.split().str.len()

    results = {}

    # Slice by text length
    df["len_bucket"] = pd.cut(df["text_len"],
                               bins=[0, 100, 300, 10000],
                               labels=["short (<100)", "medium (100-300)", "long (>300)"])
    for bucket, grp in df.groupby("len_bucket"):
        m = compute_metrics(grp["label"].values, grp["pred"].values)
        results[f"length_{bucket}"] = {
            "n": len(grp), "accuracy": m["accuracy"], "macro_f1": m["macro_f1"]
        }
        print(f"[eval] Length={bucket:20s}  n={len(grp):5d}  "
              f"F1={m['macro_f1']:.4f}  Acc={m['accuracy']:.4f}")

    # Slice by confidence
    df["conf_bucket"] = pd.cut(df["prob"],
                                bins=[0, 0.3, 0.7, 1.0],
                                labels=["low (<0.3)", "medium (0.3-0.7)", "high (>0.7)"])
    for bucket, grp in df.groupby("conf_bucket"):
        m = compute_metrics(grp["label"].values, grp["pred"].values)
        results[f"conf_{bucket}"] = {
            "n": len(grp), "accuracy": m["accuracy"], "macro_f1": m["macro_f1"]
        }
        print(f"[eval] Confidence={bucket:20s}  n={len(grp):5d}  "
              f"F1={m['macro_f1']:.4f}  Acc={m['accuracy']:.4f}")

    # Sample failure cases
    failures = df[df["correct"] == 0].sample(min(20, len(df[df["correct"] == 0])),
                                              random_state=42)
    failures[["combined", "label", "pred", "prob"]].to_csv(
        os.path.join(save_dir, "failure_cases.csv"), index=False
    )
    save_metrics(results, os.path.join(save_dir, "slice_analysis.json"))
    return results


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    set_seed()
    cnn_loaders, bert_loaders, tfidf_data, vocab = get_dataloaders()
    vocab_size = len(vocab.word2idx)

    comparison_df, bert_probs, bert_labels = compare_models(
        tfidf_data, cnn_loaders, bert_loaders, vocab_size
    )

    if bert_probs is not None:
        bert_preds = (bert_probs >= 0.5).astype(int)
        plot_confusion_matrix(bert_labels, bert_preds, "DistilBERT")
        plot_calibration(bert_labels, bert_probs, "DistilBERT")

    print("\n[eval] Done. Check experiments/results/ for all plots and tables.")


if __name__ == "__main__":
    main()
