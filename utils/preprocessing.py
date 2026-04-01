"""
utils/preprocessing.py
-----------------------
All text preprocessing steps from Chapter 3 (Section 3.5):
  3.5.1 Text Cleaning
  3.5.2 Tokenization
  3.5.3 Stop Word Removal
  3.5.4 Lowercasing
  3.5.5 Text Vectorization (TF-IDF)
"""

import re
import string
import os
import nltk
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib

# Download required NLTK resources
def download_nltk_resources():
    resources = ["stopwords", "punkt", "punkt_tab", "wordnet"]
    for r in resources:
        try:
            nltk.download(r, quiet=True)
        except Exception:
            pass

download_nltk_resources()

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

STOP_WORDS = set(stopwords.words("english"))

# ─────────────────────────────────────────────
# 3.5.1 Text Cleaning
# ─────────────────────────────────────────────
def clean_text(text: str) -> str:
    """Remove URLs, mentions, hashtag symbols, punctuation, numbers, extra spaces."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)       # URLs
    text = re.sub(r"@\w+", "", text)                            # Mentions
    text = re.sub(r"#", "", text)                               # Hashtag symbol (keep word)
    text = re.sub(r"[^\w\s]", "", text)                         # Punctuation
    text = re.sub(r"\d+", "", text)                             # Numbers
    text = re.sub(r"\s+", " ", text).strip()                    # Extra whitespace
    # Remove emojis / non-ASCII
    text = text.encode("ascii", "ignore").decode("ascii")
    return text


# ─────────────────────────────────────────────
# 3.5.4 Lowercasing
# ─────────────────────────────────────────────
def lowercase(text: str) -> str:
    return text.lower()


# ─────────────────────────────────────────────
# 3.5.2 Tokenization
# ─────────────────────────────────────────────
def tokenize(text: str) -> list:
    return word_tokenize(text)


# ─────────────────────────────────────────────
# 3.5.3 Stop Word Removal
# ─────────────────────────────────────────────
def remove_stopwords(tokens: list) -> list:
    return [t for t in tokens if t not in STOP_WORDS and len(t) > 1]


# ─────────────────────────────────────────────
# Full pipeline (steps 3.5.1 → 3.5.3 + 3.5.4)
# ─────────────────────────────────────────────
def preprocess_text(text: str) -> str:
    """Apply full preprocessing pipeline and return cleaned string."""
    text = lowercase(text)
    text = clean_text(text)
    tokens = tokenize(text)
    tokens = remove_stopwords(tokens)
    return " ".join(tokens)


def preprocess_series(series: pd.Series) -> pd.Series:
    """Apply preprocessing to a pandas Series."""
    return series.apply(preprocess_text)


# ─────────────────────────────────────────────
# Label Encoding
# ─────────────────────────────────────────────
LABEL_MAP = {"positive": 2, "neutral": 1, "negative": 0}
LABEL_NAMES = ["negative", "neutral", "positive"]


def encode_labels(labels: pd.Series) -> np.ndarray:
    """Map string labels to integers: negative=0, neutral=1, positive=2."""
    return labels.map(LABEL_MAP).fillna(1).astype(int).values


def decode_labels(encoded: np.ndarray) -> list:
    reverse = {v: k for k, v in LABEL_MAP.items()}
    return [reverse.get(e, "neutral") for e in encoded]


# ─────────────────────────────────────────────
# 3.5.5 TF-IDF Vectorization (for Traditional ML)
# ─────────────────────────────────────────────
def build_tfidf_vectorizer(max_features: int = 10000, ngram_range=(1, 2)):
    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        sublinear_tf=True,
    )


# ─────────────────────────────────────────────
# Data Loading + Train/Test Split (Section 3.3 / 3.7)
# ─────────────────────────────────────────────
def load_dataset(filepath: str, text_col: str = "text", label_col: str = "label") -> pd.DataFrame:
    """Load CSV dataset. Auto-generates sample if file not found."""
    if not os.path.exists(filepath):
        print(f"[Preprocessing] Dataset not found at '{filepath}'. Generating sample...")
        from data.generate_sample import generate_sample_dataset
        return generate_sample_dataset(output_path=filepath)
    df = pd.read_csv(filepath)
    assert text_col in df.columns, f"Column '{text_col}' not found."
    assert label_col in df.columns, f"Column '{label_col}' not found."
    print(f"[Preprocessing] Loaded {len(df)} rows from '{filepath}'")
    return df


def prepare_data(
    filepath: str = "data/sample_tweets.csv",
    text_col: str = "text",
    label_col: str = "label",
    test_size: float = 0.2,   # Section 3.3: 80/20 split
    random_state: int = 42,
):
    """
    Full data preparation pipeline:
    1. Load dataset
    2. Preprocess text
    3. Encode labels
    4. 80/20 train-test split
    Returns: X_train, X_test, y_train, y_test, df
    """
    df = load_dataset(filepath, text_col, label_col)

    print("[Preprocessing] Cleaning and preprocessing text...")
    df["clean_text"] = preprocess_series(df[text_col])
    df["encoded_label"] = encode_labels(df[label_col])

    # Ensure NumPy arrays are used for compatibility with sklearn train_test_split
    X = df["clean_text"].to_numpy(dtype=object)
    y = df["encoded_label"].to_numpy(dtype=int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    print(f"[Preprocessing] Train: {len(X_train)} | Test: {len(X_test)}")
    return X_train, X_test, y_train, y_test, df


def get_tfidf_features(X_train, X_test, max_features=10000, save_dir="outputs"):
    """Fit TF-IDF on train, transform both sets. Saves vectorizer."""
    os.makedirs(save_dir, exist_ok=True)
    vectorizer = build_tfidf_vectorizer(max_features=max_features)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    joblib.dump(vectorizer, os.path.join(save_dir, "tfidf_vectorizer.pkl"))
    print(f"[Preprocessing] TF-IDF features: {X_train_tfidf.shape[1]}")
    return X_train_tfidf, X_test_tfidf, vectorizer
