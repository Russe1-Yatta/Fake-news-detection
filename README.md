# Fake News Detection System
### 6INTELSY Final Project — Holy Angel University, School of Computing
**2nd Semester, School Year 2025–2026**

> **⚠️ Academic project only. Not for production use or content moderation.**

---

## Project Overview

An end-to-end fake news / misinformation detection system combining:
- **NLP + Deep Learning** — Fine-tuned DistilBERT for binary text classification
- **CNN component** — Text-CNN with parallel Conv1D filters (n-gram detection)
- **ML baselines** — Logistic Regression + Naive Bayes on TF-IDF features
- **Reinforcement Learning** — Q-learning threshold-tuning agent that minimizes false positives
- **Ethics & Policy** — Model card, ethics statement, fairness checks

**Dataset:** [WELFake](https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification) (72,134 articles, CC0)

---

## Quick Start

```bash
# 1. Clone and install
git clone https://github.com/YOUR_USERNAME/fakenews-detection.git
cd fakenews-detection
pip install -r requirements.txt

# 2. Download dataset (see data/get_data.py for instructions)
python data/get_data.py

# 3. Full pipeline (train all models + evaluate)
bash run.sh

# 4. Ablation experiments only
bash run.sh --ablation
```

**Colab users:** See `notebooks/01_eda.ipynb` for a step-by-step walkthrough with Drive mounting.

---

## Results Summary

| Model                | Accuracy | Macro-F1 |
|----------------------|----------|----------|
| Logistic Regression  | —        | —        |
| Naive Bayes          | —        | —        |
| Text-CNN             | —        | —        |
| DistilBERT           | —        | —        |
| DistilBERT + RL      | —        | —        |

*(Fill in after training)*

---

## Repository Structure

```
fakenews-detection/
├── README.md
├── requirements.txt
├── run.sh                        # one-command reproduce
├── data/
│   ├── README.md                 # download instructions
│   └── get_data.py               # dataset verification
├── src/
│   ├── data_pipeline.py          # loading, cleaning, splitting, tokenization
│   ├── models/
│   │   ├── textcnn.py            # CNN component
│   │   └── distilbert_clf.py     # core DL model
│   ├── train.py                  # unified training script
│   ├── eval.py                   # evaluation, plots, slice analysis
│   ├── rl_agent.py               # Q-learning threshold agent
│   └── utils/
│       └── metrics.py            # shared metric helpers
├── notebooks/
│   └── 01_eda.ipynb              # exploratory data analysis
├── experiments/
│   ├── configs/config.yaml       # all hyperparameters
│   ├── logs/                     # training logs (.json)
│   └── results/                  # metrics, plots, Q-table
└── docs/
    ├── proposal.pdf
    ├── checkpoint.pdf
    ├── final_report.pdf
    ├── slides.pdf
    ├── model_card.md
    └── ethics_statement.md
```

---

## Components

### NLP Component
TF-IDF feature extraction (bigrams, 10k features) feeds ML baselines.
DistilBERT provides contextual embeddings for the deep learning classifier.

### CNN Component
Text-CNN (`src/models/textcnn.py`) applies parallel Conv1D filters of kernel
sizes [2, 3, 4] to detect n-gram patterns indicative of fake news.
An ablation study compares kernel size configurations [2,3], [2,3,4], [3,4,5].

### RL Component
A Q-learning agent (`src/rl_agent.py`) learns adaptive decision thresholds
per confidence bucket. It uses an asymmetric reward function that penalizes
false positives (real news flagged as fake) twice as heavily as false negatives,
reflecting the higher societal cost of censoring legitimate journalism.

---

## Team

| Role | Name |
|------|------|
| Project Lead / Integration | (Your name) |
| Data & Ethics Lead | (Your name) |
| Modeling Lead | (Your name) |
| Evaluation & MLOps Lead | (Your name) |

---

## Citation

```bibtex
@misc{fakenewsdetect2026,
  title  = {Fake News Detection with CNN, DistilBERT, and RL Threshold Tuning},
  author = {(Your name)},
  year   = {2026},
  note   = {6INTELSY Final Project, Holy Angel University}
}
```

## License
MIT License — see LICENSE file.
