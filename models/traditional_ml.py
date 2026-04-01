"""
models/traditional_ml.py
--------------------------
Chapter 3, Section 3.6.1 — Traditional Machine Learning Models
Models:
  - Logistic Regression
  - Support Vector Machine (SVM)
  - Naïve Bayes

All use TF-IDF vectorization (Section 3.5.5).
"""

import os
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer

from utils.evaluation import compute_metrics, plot_confusion_matrix

MODELS = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        C=1.0,
        solver="lbfgs",
        multi_class="multinomial",
        random_state=42,
    ),
    "Support Vector Machine": LinearSVC(
        C=1.0,
        max_iter=2000,
        random_state=42,
    ),
    "Naive Bayes": MultinomialNB(alpha=0.5),
}


def build_pipeline(model, max_features: int = 10000):
    """
    Build a sklearn Pipeline:
      TF-IDF Vectorizer → Classifier
    This encapsulates Section 3.5.5 + Section 3.6.1.
    Note: MultinomialNB requires non-negative features (TF-IDF works fine).
    """
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=max_features,
            ngram_range=(1, 2),
            sublinear_tf=True,
        )),
        ("clf", model),
    ])


def train_traditional_models(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    save_dir: str = "outputs",
) -> list:
    """
    Train and evaluate all three traditional ML models.
    Returns list of metric dicts for comparison table.
    """
    os.makedirs(save_dir, exist_ok=True)
    all_results = []

    print("\n" + "="*60)
    print("  TRADITIONAL MACHINE LEARNING MODELS")
    print("  (Logistic Regression | SVM | Naïve Bayes)")
    print("="*60)

    for model_name, model in MODELS.items():
        print(f"\n[TraditionalML] Training: {model_name}...")
        pipeline = build_pipeline(model)
        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)
        metrics = compute_metrics(y_test, y_pred, model_name=model_name)
        all_results.append(metrics)

        # Plot confusion matrix
        plot_confusion_matrix(y_test, y_pred, model_name=model_name, save_dir=save_dir)

        # Save model
        model_path = os.path.join(save_dir, f"model_{model_name.replace(' ', '_')}.pkl")
        joblib.dump(pipeline, model_path)
        print(f"[TraditionalML] Model saved → {model_path}")

    return all_results


def predict_single(text: str, model_path: str) -> str:
    """Load a saved pipeline and predict sentiment for a single tweet."""
    from utils.preprocessing import preprocess_text
    pipeline = joblib.load(model_path)
    clean = preprocess_text(text)
    pred = pipeline.predict([clean])[0]
    label_map = {0: "negative", 1: "neutral", 2: "positive"}
    return label_map.get(pred, "neutral")


if __name__ == "__main__":
    from utils.preprocessing import prepare_data
    X_train, X_test, y_train, y_test, df = prepare_data()
    results = train_traditional_models(X_train, X_test, y_train, y_test)
    print("\nDone. Results:", results)
