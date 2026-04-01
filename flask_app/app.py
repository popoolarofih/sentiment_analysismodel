"""
app.py — Flask backend for Sentiment Analysis on Election-Based Dataset
Author : Oyewale Kozeem Ajibola | FUNAAB B.Sc. Computer Science 2026

Routes:
  GET  /           → Main UI
  POST /predict    → Predict sentiment for a tweet
  GET  /results    → View saved model comparison results
  GET  /health     → API health check
"""

import os
import re
import json
import joblib
import numpy as np

import nltk
for r in ["stopwords", "punkt", "punkt_tab"]:
    nltk.download(r, quiet=True)
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from flask import Flask, render_template, request, jsonify

# ── Optional: torch + transformers for BERT ──
try:
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

app = Flask(__name__)

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
OUTPUTS_DIR   = os.path.join(os.path.dirname(__file__), "..", "sentiment_project", "outputs")
STOP_WORDS    = set(stopwords.words("english"))
LABEL_MAP     = {0: "negative", 1: "neutral", 2: "positive"}
LABEL_COLORS  = {"positive": "success", "neutral": "warning", "negative": "danger"}
LABEL_ICONS   = {"positive": "▲", "neutral": "■", "negative": "▼"}

# ─────────────────────────────────────────────
# PREPROCESSING
# ─────────────────────────────────────────────
def preprocess(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = text.encode("ascii", "ignore").decode("ascii")
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 1]
    return " ".join(tokens)

# ─────────────────────────────────────────────
# MODEL LOADERS
# ─────────────────────────────────────────────
_loaded_models = {}

def load_sklearn_model(name: str):
    key = name.replace(" ", "_")
    if key not in _loaded_models:
        path = os.path.join(OUTPUTS_DIR, f"model_{key}.pkl")
        if os.path.exists(path):
            _loaded_models[key] = joblib.load(path)
        else:
            return None
    return _loaded_models[key]

def load_bert_model():
    if not TORCH_AVAILABLE:
        return None, None
    key = "DistilBERT"
    if key not in _loaded_models:
        path = os.path.join(OUTPUTS_DIR, "model_DistilBERT")
        if os.path.exists(path):
            tokenizer = AutoTokenizer.from_pretrained(path)
            model = AutoModelForSequenceClassification.from_pretrained(path)
            model.eval()
            _loaded_models[key] = (tokenizer, model)
        else:
            return None, None
    return _loaded_models[key]

def predict_sklearn(text: str, model_name: str) -> dict:
    pipeline = load_sklearn_model(model_name)
    if pipeline is None:
        return {"error": f"Model '{model_name}' not found. Run training first."}
    clean = preprocess(text)
    pred  = pipeline.predict([clean])[0]
    label = LABEL_MAP.get(int(pred), "neutral")

    # get probabilities if available
    probs = {}
    if hasattr(pipeline, "predict_proba"):
        try:
            p = pipeline.predict_proba([clean])[0]
            classes = pipeline.classes_
            probs = {LABEL_MAP.get(int(c), str(c)): round(float(v)*100, 1) for c, v in zip(classes, p)}
        except Exception:
            pass

    return {"label": label, "probabilities": probs, "clean_text": clean}

def predict_bert(text: str) -> dict:
    tokenizer, model = load_bert_model()
    if tokenizer is None:
        return {"error": "DistilBERT model not found. Run training first."}
    clean = preprocess(text)
    enc   = tokenizer(clean, return_tensors="pt", truncation=True, max_length=128, padding=True)
    with torch.no_grad():
        logits = model(**enc).logits
    probs_tensor = torch.softmax(logits, dim=1)[0]
    pred  = logits.argmax(dim=1).item()
    label = LABEL_MAP.get(pred, "neutral")
    probs = {LABEL_MAP[i]: round(float(probs_tensor[i])*100, 1) for i in range(3)}
    return {"label": label, "probabilities": probs, "clean_text": clean}

# ─────────────────────────────────────────────
# AVAILABLE MODELS
# ─────────────────────────────────────────────
def get_available_models():
    models = []
    sklearn_names = [
        ("Logistic_Regression",    "Logistic Regression"),
        ("Support_Vector_Machine", "Support Vector Machine"),
        ("Naive_Bayes",            "Naive Bayes"),
    ]
    for key, label in sklearn_names:
        path = os.path.join(OUTPUTS_DIR, f"model_{key}.pkl")
        models.append({"id": key, "label": label, "available": os.path.exists(path), "type": "ML"})

    bert_path = os.path.join(OUTPUTS_DIR, "model_DistilBERT")
    models.append({
        "id": "DistilBERT", "label": "DistilBERT (Transformer)",
        "available": os.path.exists(bert_path) and TORCH_AVAILABLE, "type": "Transformer"
    })
    return models

# ─────────────────────────────────────────────
# LOAD RESULTS CSV
# ─────────────────────────────────────────────
def load_comparison_results():
    path = os.path.join(OUTPUTS_DIR, "model_comparison.csv")
    if not os.path.exists(path):
        return []
    import csv
    rows = []
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({
                "model":     row["Model"],
                "accuracy":  float(row["Accuracy"]),
                "precision": float(row["Precision"]),
                "recall":    float(row["Recall"]),
                "f1":        float(row["F1-Score"]),
            })
    return rows

# ─────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────
@app.route("/")
def index():
    models  = get_available_models()
    results = load_comparison_results()
    return render_template("index.html", models=models, results=results)


@app.route("/predict", methods=["POST"])
def predict():
    data       = request.get_json()
    tweet_text = (data or {}).get("text", "").strip()
    model_id   = (data or {}).get("model", "Logistic_Regression")

    if not tweet_text:
        return jsonify({"error": "No text provided."}), 400
    if len(tweet_text) > 1000:
        return jsonify({"error": "Text too long (max 1000 characters)."}), 400

    if model_id == "DistilBERT":
        result = predict_bert(tweet_text)
    else:
        result = predict_sklearn(tweet_text, model_id)

    if "error" in result:
        return jsonify(result), 500

    label  = result["label"]
    result["color"] = LABEL_COLORS.get(label, "secondary")
    result["icon"]  = LABEL_ICONS.get(label, "■")
    result["model"] = model_id
    return jsonify(result)


@app.route("/health")
def health():
    return jsonify({
        "status":  "ok",
        "torch":   TORCH_AVAILABLE,
        "outputs": os.path.exists(OUTPUTS_DIR),
        "models":  [m["id"] for m in get_available_models() if m["available"]],
    })


if __name__ == "__main__":
    print("=" * 55)
    print("  Flask Sentiment Analysis App — FUNAAB 2026")
    print(f"  Outputs dir: {OUTPUTS_DIR}")
    print(f"  Available models: {[m['id'] for m in get_available_models() if m['available']]}")
    print("=" * 55)
    app.run(debug=True, port=5000)
