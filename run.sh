#!/usr/bin/env bash
# run.sh — One-command reproduce for 6INTELSY Final Project
# Usage:
#   bash run.sh           → full pipeline
#   bash run.sh --ablation → run ablation experiments only
# ─────────────────────────────────────────────────────────────────────────────
set -e
echo "============================================================"
echo " Fake News Detection — Full Reproduce Pipeline"
echo "============================================================"

# ── Environment check ────────────────────────────────────────────────────────
python -c "import torch; print(f'PyTorch {torch.__version__} | CUDA: {torch.cuda.is_available()}')"
python -c "import transformers; print(f'Transformers {transformers.__version__}')"

# ── 1. Data ──────────────────────────────────────────────────────────────────
echo ""
echo "[1/5] Verifying dataset..."
python data/get_data.py

# ── 2. Train all models ──────────────────────────────────────────────────────
echo ""
echo "[2/5] Training baselines (LR + Naive Bayes)..."
python src/train.py --model baseline

echo ""
echo "[3/5] Training Text-CNN..."
python src/train.py --model cnn

echo ""
echo "[4/5] Training DistilBERT (core model)..."
python src/train.py --model bert

echo ""
echo "[4b/5] Training RL threshold agent..."
python src/train.py --model rl

# ── 3. Ablations ─────────────────────────────────────────────────────────────
if [[ "$1" == "--ablation" ]]; then
  echo ""
  echo "[5/5] Running ablations..."
  python src/train.py --ablation kernels
fi

# ── 4. Evaluate ──────────────────────────────────────────────────────────────
echo ""
echo "[5/5] Running evaluation & generating plots..."
python src/eval.py

echo ""
echo "============================================================"
echo " Done. Results in experiments/results/"
echo "============================================================"
