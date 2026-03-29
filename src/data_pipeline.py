"""
data_pipeline.py
Handles loading, cleaning, splitting, and tokenizing the WELFake dataset.
Dataset: https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification
"""

import os
import re
import random
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import DistilBertTokenizerFast

# ── Reproducibility ───────────────────────────────────────────────────────────
SEED = 42

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed()

# ── Constants ─────────────────────────────────────────────────────────────────
DATA_PATH      = os.environ.get("DATA_PATH", "data/WELFake_Dataset.csv")
MAX_LENGTH     = 256   # tokens for DistilBERT
TFIDF_MAX_FEAT = 10000
BATCH_SIZE     = 16

# ── 1. Load & basic sanity check ─────────────────────────────────────────────

def load_raw(path: str = DATA_PATH) -> pd.DataFrame:
    """Load WELFake CSV. Columns: Unnamed:0, title, text, label (0=fake,1=real)."""
    df = pd.read_csv(path)
    print(f"[data] Loaded {len(df):,} rows  |  columns: {list(df.columns)}")
    print(f"[data] Label distribution:\n{df['label'].value_counts()}\n")
    return df


# ── 2. Text cleaning ──────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """Lowercase, strip HTML tags, collapse whitespace."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)           # remove HTML
    text = re.sub(r"http\S+|www\.\S+", " ", text)  # remove URLs
    text = re.sub(r"[^a-z0-9\s.,!?']", " ", text)  # keep basic punctuation
    text = re.sub(r"\s+", " ", text).strip()
    return text


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Merge title + text, clean, drop nulls."""
    df = df.copy()
    df["title"]  = df["title"].fillna("")
    df["text"]   = df["text"].fillna("")
    df["combined"] = df["title"] + " " + df["text"]
    df["combined"] = df["combined"].apply(clean_text)
    df = df[df["combined"].str.len() > 20].reset_index(drop=True)
    print(f"[data] After cleaning: {len(df):,} rows")
    return df


# ── 3. Train / Val / Test split (stratified, no leakage) ──────────────────────

def make_splits(df: pd.DataFrame, val_size=0.1, test_size=0.1):
    """
    Stratified split → 80% train / 10% val / 10% test.
    Returns three DataFrames.
    """
    train_val, test = train_test_split(
        df, test_size=test_size, stratify=df["label"], random_state=SEED
    )
    relative_val = val_size / (1 - test_size)
    train, val = train_test_split(
        train_val, test_size=relative_val, stratify=train_val["label"], random_state=SEED
    )
    print(f"[data] Splits — train: {len(train):,}  val: {len(val):,}  test: {len(test):,}")
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


# ── 4. TF-IDF features (for ML baselines + NLP component evidence) ────────────

def build_tfidf(train_texts, val_texts, test_texts, max_features=TFIDF_MAX_FEAT):
    """Fit TF-IDF on train only; transform all splits."""
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=3,
    )
    X_train = vectorizer.fit_transform(train_texts)
    X_val   = vectorizer.transform(val_texts)
    X_test  = vectorizer.transform(test_texts)
    print(f"[data] TF-IDF vocab size: {len(vectorizer.vocabulary_):,}")
    return X_train, X_val, X_test, vectorizer


# ── 5. PyTorch Dataset for Text-CNN ──────────────────────────────────────────

class VocabBuilder:
    """Simple word-level vocabulary for Text-CNN."""
    PAD, UNK = "<PAD>", "<UNK>"

    def __init__(self, max_vocab=30000):
        self.max_vocab = max_vocab
        self.word2idx  = {self.PAD: 0, self.UNK: 1}
        self.idx2word  = {0: self.PAD, 1: self.UNK}

    def build(self, texts):
        from collections import Counter
        counter = Counter(w for t in texts for w in t.split())
        for word, _ in counter.most_common(self.max_vocab - 2):
            idx = len(self.word2idx)
            self.word2idx[word] = idx
            self.idx2word[idx]  = word
        print(f"[data] Vocab size: {len(self.word2idx):,}")
        return self

    def encode(self, text, max_len=256):
        tokens = text.split()[:max_len]
        ids    = [self.word2idx.get(t, 1) for t in tokens]
        pad    = [0] * (max_len - len(ids))
        return ids + pad


class TextDataset(Dataset):
    """Dataset for Text-CNN (word-index sequences)."""

    def __init__(self, texts, labels, vocab: VocabBuilder, max_len=256):
        self.encodings = [torch.tensor(vocab.encode(t, max_len), dtype=torch.long)
                          for t in texts]
        self.labels    = torch.tensor(labels.tolist(), dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {"input_ids": self.encodings[idx], "labels": self.labels[idx]}


# ── 6. HuggingFace Dataset for DistilBERT ────────────────────────────────────

class BERTDataset(Dataset):
    """Tokenized dataset for DistilBERT."""

    def __init__(self, texts, labels, tokenizer, max_length=MAX_LENGTH):
        self.encodings = tokenizer(
            list(texts),
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        )
        self.labels = torch.tensor(list(labels), dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


# ── 7. Convenience loader (used by train.py) ─────────────────────────────────

def get_dataloaders(batch_size=BATCH_SIZE):
    """
    Full pipeline: load → clean → split → build vocab → return loaders.
    Returns:
        cnn_loaders  : (train, val, test) DataLoader for Text-CNN
        bert_loaders : (train, val, test) DataLoader for DistilBERT
        tfidf_data   : (X_train, X_val, X_test, y_train, y_val, y_test, vectorizer)
        vocab        : VocabBuilder instance
    """
    df            = load_raw()
    df            = preprocess(df)
    train, val, test = make_splits(df)

    # ── TF-IDF ──
    X_tr, X_v, X_te, vec = build_tfidf(
        train["combined"], val["combined"], test["combined"]
    )
    tfidf_data = (X_tr, X_v, X_te,
                  train["label"].values, val["label"].values, test["label"].values,
                  vec)

    # ── Text-CNN vocab ──
    vocab = VocabBuilder().build(train["combined"])
    cnn_train = TextDataset(train["combined"], train["label"], vocab)
    cnn_val   = TextDataset(val["combined"],   val["label"],   vocab)
    cnn_test  = TextDataset(test["combined"],  test["label"],  vocab)
    cnn_loaders = (
        DataLoader(cnn_train, batch_size=batch_size, shuffle=True),
        DataLoader(cnn_val,   batch_size=batch_size),
        DataLoader(cnn_test,  batch_size=batch_size),
    )

    # ── DistilBERT tokenizer ──
    tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")
    bert_train = BERTDataset(train["combined"], train["label"], tokenizer)
    bert_val   = BERTDataset(val["combined"],   val["label"],   tokenizer)
    bert_test  = BERTDataset(test["combined"],  test["label"],  tokenizer)
    bert_loaders = (
        DataLoader(bert_train, batch_size=batch_size, shuffle=True),
        DataLoader(bert_val,   batch_size=batch_size),
        DataLoader(bert_test,  batch_size=batch_size),
    )

    return cnn_loaders, bert_loaders, tfidf_data, vocab


if __name__ == "__main__":
    get_dataloaders()
