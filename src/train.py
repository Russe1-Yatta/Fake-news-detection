"""
train.py
Unified training script. Trains:
  1. ML baselines    — Logistic Regression + Naive Bayes (TF-IDF)
  2. Text-CNN        — CNN component
  3. DistilBERT      — core deep learning model
  4. RL agent        — threshold tuning on DistilBERT val-set predictions

Usage:
    python src/train.py --model all          # train everything (default)
    python src/train.py --model baseline
    python src/train.py --model cnn
    python src/train.py --model bert
    python src/train.py --model rl
    python src/train.py --ablation lr        # ablation: learning rate sweep
    python src/train.py --ablation depth     # ablation: CNN kernel sizes
"""

import os
import sys
import json
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR

sys.path.insert(0, os.path.dirname(__file__))

from data_pipeline import get_dataloaders, set_seed, SEED
from models.textcnn import build_textcnn
from models.distilbert_clf import build_distilbert
from utils.metrics import compute_metrics, save_metrics

DEVICE   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LOG_DIR  = "experiments/logs"
RES_DIR  = "experiments/results"
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(RES_DIR, exist_ok=True)

print(f"[train] Device: {DEVICE}")


# ── 1. ML Baselines ───────────────────────────────────────────────────────────

def train_baselines(tfidf_data):
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes   import MultinomialNB
    from sklearn.preprocessing import MaxAbsScaler

    X_tr, X_v, X_te, y_tr, y_v, y_te, _ = tfidf_data

    # Scale for LR (NB needs raw counts so skip scaling for it)
    scaler = MaxAbsScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_v_s  = scaler.transform(X_v)
    X_te_s = scaler.transform(X_te)

    results = {}

    # Logistic Regression
    print("\n[baseline] Training Logistic Regression...")
    lr = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs",
                            multi_class="ovr", random_state=SEED)
    lr.fit(X_tr_s, y_tr)
    results["logistic_regression"] = {
        "val":  compute_metrics(y_v,  lr.predict(X_v_s)),
        "test": compute_metrics(y_te, lr.predict(X_te_s)),
    }
    print(f"  Val  F1={results['logistic_regression']['val']['macro_f1']:.4f}")
    print(f"  Test F1={results['logistic_regression']['test']['macro_f1']:.4f}")

    # Naive Bayes (non-negative TF-IDF)
    print("\n[baseline] Training Multinomial Naive Bayes...")
    nb = MultinomialNB(alpha=0.1)
    nb.fit(X_tr, y_tr)
    results["naive_bayes"] = {
        "val":  compute_metrics(y_v,  nb.predict(X_v)),
        "test": compute_metrics(y_te, nb.predict(X_te)),
    }
    print(f"  Val  F1={results['naive_bayes']['val']['macro_f1']:.4f}")
    print(f"  Test F1={results['naive_bayes']['test']['macro_f1']:.4f}")

    save_metrics(results, os.path.join(RES_DIR, "baseline_results.json"))
    return results, lr, nb, scaler


# ── 2. Text-CNN ───────────────────────────────────────────────────────────────

def train_textcnn(cnn_loaders, vocab_size, config=None, tag="textcnn"):
    cfg = config or {}
    model = build_textcnn(vocab_size, cfg).to(DEVICE)
    train_loader, val_loader, _ = cnn_loaders

    lr         = cfg.get("lr",     1e-3)
    epochs     = cfg.get("epochs", 10)
    criterion  = nn.CrossEntropyLoss()
    optimizer  = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler  = OneCycleLR(optimizer, max_lr=lr,
                            steps_per_epoch=len(train_loader), epochs=epochs)

    best_f1   = 0.0
    log_rows  = []

    print(f"\n[CNN] Training TextCNN ({tag}) for {epochs} epochs...")
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            ids    = batch["input_ids"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(ids), labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            train_loss += loss.item()

        val_metrics = _evaluate_model(model, val_loader, "cnn")
        log_rows.append({"epoch": epoch,
                         "train_loss": train_loss / len(train_loader),
                         **val_metrics})
        print(f"  Epoch {epoch:2d} | loss={train_loss/len(train_loader):.4f} "
              f"| val_f1={val_metrics['macro_f1']:.4f} "
              f"| val_acc={val_metrics['accuracy']:.4f}")

        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            torch.save(model.state_dict(),
                       os.path.join(LOG_DIR, f"{tag}_best.pt"))

    _save_log(log_rows, os.path.join(LOG_DIR, f"{tag}_log.json"))
    model.load_state_dict(torch.load(os.path.join(LOG_DIR, f"{tag}_best.pt"),
                                     map_location=DEVICE))
    return model, log_rows


# ── 3. DistilBERT ─────────────────────────────────────────────────────────────

def train_distilbert(bert_loaders, config=None, tag="distilbert"):
    cfg    = config or {}
    model  = build_distilbert(cfg).to(DEVICE)
    train_loader, val_loader, _ = bert_loaders

    lr        = cfg.get("lr",     2e-5)
    epochs    = cfg.get("epochs", 3)
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = OneCycleLR(optimizer, max_lr=lr,
                           steps_per_epoch=len(train_loader), epochs=epochs)

    best_f1  = 0.0
    log_rows = []

    print(f"\n[BERT] Training DistilBERT ({tag}) for {epochs} epochs...")
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        t0 = time.time()
        for batch in train_loader:
            ids   = batch["input_ids"].to(DEVICE)
            masks = batch["attention_mask"].to(DEVICE)
            lbls  = batch["labels"].to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(ids, masks), lbls)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            train_loss += loss.item()

        val_metrics = _evaluate_model(model, val_loader, "bert")
        elapsed = time.time() - t0
        log_rows.append({"epoch": epoch,
                         "train_loss": train_loss / len(train_loader),
                         "elapsed_s": round(elapsed, 1),
                         **val_metrics})
        print(f"  Epoch {epoch:2d} | loss={train_loss/len(train_loader):.4f} "
              f"| val_f1={val_metrics['macro_f1']:.4f} "
              f"| val_acc={val_metrics['accuracy']:.4f} "
              f"| {elapsed:.0f}s")

        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            torch.save(model.state_dict(),
                       os.path.join(LOG_DIR, f"{tag}_best.pt"))

    _save_log(log_rows, os.path.join(LOG_DIR, f"{tag}_log.json"))
    model.load_state_dict(torch.load(os.path.join(LOG_DIR, f"{tag}_best.pt"),
                                     map_location=DEVICE))
    return model, log_rows


# ── 4. RL agent ───────────────────────────────────────────────────────────────

def train_rl(model, val_loader):
    from rl_agent import train_agent
    print("\n[RL] Extracting DistilBERT val probabilities...")
    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for batch in val_loader:
            ids   = batch["input_ids"].to(DEVICE)
            masks = batch["attention_mask"].to(DEVICE)
            logits = model(ids, masks)
            probs  = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            all_probs.extend(probs)
            all_labels.extend(batch["labels"].numpy())

    probs  = np.array(all_probs)
    labels = np.array(all_labels)
    agent, env = train_agent(probs, labels, episodes=300, save_dir=RES_DIR)
    return agent, env


# ── Helpers ───────────────────────────────────────────────────────────────────

def _evaluate_model(model, loader, model_type="bert") -> dict:
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            lbls = batch["labels"].to(DEVICE)
            if model_type == "bert":
                logits = model(batch["input_ids"].to(DEVICE),
                               batch["attention_mask"].to(DEVICE))
            else:
                logits = model(batch["input_ids"].to(DEVICE))
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(lbls.cpu().numpy())
    return compute_metrics(np.array(all_labels), np.array(all_preds))


def _save_log(rows, path):
    with open(path, "w") as f:
        json.dump(rows, f, indent=2)


# ── Ablations ─────────────────────────────────────────────────────────────────

def run_ablations(cnn_loaders, vocab_size):
    """
    Ablation 1: CNN kernel size variants
    Ablation 2: Learning rate sweep for DistilBERT (run on small subset)
    """
    print("\n" + "="*50)
    print("ABLATION 1: Text-CNN kernel size variants")
    print("="*50)
    ablation_results = {}

    for kernel_cfg, tag in [
        ([2, 3],    "cnn_k23"),
        ([2, 3, 4], "cnn_k234"),     # default
        ([3, 4, 5], "cnn_k345"),
    ]:
        _, log = train_textcnn(cnn_loaders, vocab_size,
                               config={"kernel_sizes": kernel_cfg, "epochs": 5},
                               tag=tag)
        best_f1 = max(r["macro_f1"] for r in log)
        ablation_results[tag] = {"kernel_sizes": kernel_cfg, "best_val_f1": best_f1}
        print(f"  {tag}: best_val_f1 = {best_f1:.4f}")

    save_metrics(ablation_results, os.path.join(RES_DIR, "ablation_cnn_kernels.json"))
    return ablation_results


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",    default="all",
                        choices=["all", "baseline", "cnn", "bert", "rl"])
    parser.add_argument("--ablation", default=None,
                        choices=["lr", "depth", "kernels"])
    args = parser.parse_args()

    set_seed()
    cnn_loaders, bert_loaders, tfidf_data, vocab = get_dataloaders()
    vocab_size = len(vocab.word2idx)

    if args.ablation:
        run_ablations(cnn_loaders, vocab_size)
        return

    if args.model in ("all", "baseline"):
        train_baselines(tfidf_data)

    if args.model in ("all", "cnn"):
        train_textcnn(cnn_loaders, vocab_size)

    bert_model = None
    if args.model in ("all", "bert"):
        bert_model, _ = train_distilbert(bert_loaders)

    if args.model in ("all", "rl"):
        if bert_model is None:
            # Load saved model if BERT was already trained
            bert_model = build_distilbert().to(DEVICE)
            ckpt = os.path.join(LOG_DIR, "distilbert_best.pt")
            if os.path.exists(ckpt):
                bert_model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
            else:
                print("[RL] Warning: no saved BERT checkpoint found. "
                      "Run --model bert first.")
                return
        _, val_loader, _ = bert_loaders
        train_rl(bert_model, val_loader)

    print("\n[train] All done. Results saved to experiments/results/")


if __name__ == "__main__":
    main()
