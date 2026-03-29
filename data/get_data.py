"""
data/get_data.py
Dataset: WELFake
Source : https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification
License: CC0 (Public Domain)
Size   : ~72,000 articles, ~87 MB

──────────────────────────────────────────────────────
HOW TO DOWNLOAD (choose one method):
──────────────────────────────────────────────────────

METHOD A — Kaggle API (recommended for Colab):
    !pip install kaggle
    # Upload your kaggle.json API key first, then:
    !kaggle datasets download -d saurabhshahane/fake-news-classification
    !unzip fake-news-classification.zip -d data/
    # Rename if needed:
    # mv data/WELFake_Dataset.csv data/WELFake_Dataset.csv

METHOD B — Manual download:
    1. Go to: https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification
    2. Download WELFake_Dataset.csv
    3. Place it at: data/WELFake_Dataset.csv

METHOD C — Google Drive (if you've already uploaded it):
    from google.colab import drive
    drive.mount('/content/drive')
    import shutil
    shutil.copy('/content/drive/MyDrive/WELFake_Dataset.csv', 'data/')
──────────────────────────────────────────────────────
"""

import os
import sys


EXPECTED_PATH = os.path.join("data", "WELFake_Dataset.csv")
EXPECTED_ROWS = 72000   # approximate


def verify_dataset():
    if not os.path.exists(EXPECTED_PATH):
        print(f"[data] ERROR: Dataset not found at '{EXPECTED_PATH}'")
        print("[data] Please follow the download instructions in data/README.md")
        print("[data] or run: kaggle datasets download -d saurabhshahane/fake-news-classification")
        sys.exit(1)

    import pandas as pd
    df = pd.read_csv(EXPECTED_PATH, nrows=5)
    required_cols = {"title", "text", "label"}
    if not required_cols.issubset(df.columns):
        print(f"[data] ERROR: Expected columns {required_cols}, got {set(df.columns)}")
        sys.exit(1)

    # Full row count
    nrows = sum(1 for _ in open(EXPECTED_PATH)) - 1  # subtract header
    print(f"[data] Dataset found: {nrows:,} rows at '{EXPECTED_PATH}'")
    print(f"[data] Columns: {list(df.columns)}")
    print("[data] Dataset OK.")


if __name__ == "__main__":
    verify_dataset()
