"""
utils/evaluation.py
--------------------
Performance evaluation metrics from Chapter 3 (Section 3.8):
  3.8.1 Accuracy
  3.8.2 Precision
  3.8.3 Recall
  3.8.4 F1-Score
Plus: Confusion Matrix, Classification Report, Result Comparison Table
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

LABEL_NAMES = ["negative", "neutral", "positive"]


# ─────────────────────────────────────────────
# Core Metrics (Section 3.8)
# ─────────────────────────────────────────────
def compute_metrics(y_true, y_pred, model_name: str = "Model") -> dict:
    """
    Compute Accuracy, Precision, Recall, F1-Score (macro).
    Equations from Chapter 3:
      Accuracy  = (TP + TN) / (TP + TN + FP + FN)
      Precision = TP / (TP + FP)
      Recall    = TP / (TP + FN)
      F1        = 2 * (Precision * Recall) / (Precision + Recall)
    """
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

    metrics = {
        "Model": model_name,
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1-Score": round(f1, 4),
    }

    print(f"\n{'─'*50}")
    print(f"  Results: {model_name}")
    print(f"{'─'*50}")
    print(f"  Accuracy : {acc:.4f} ({acc*100:.2f}%)")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall   : {rec:.4f}")
    print(f"  F1-Score : {f1:.4f}")
    print(f"{'─'*50}")
    print(classification_report(y_true, y_pred, target_names=LABEL_NAMES, zero_division=0))

    return metrics


# ─────────────────────────────────────────────
# Confusion Matrix Plot
# ─────────────────────────────────────────────
def plot_confusion_matrix(y_true, y_pred, model_name: str, save_dir: str = "outputs"):
    os.makedirs(save_dir, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(7, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=LABEL_NAMES,
        yticklabels=LABEL_NAMES,
    )
    plt.title(f"Confusion Matrix — {model_name}", fontsize=13, fontweight="bold")
    plt.ylabel("Actual Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    filename = os.path.join(save_dir, f"confusion_matrix_{model_name.replace(' ', '_')}.png")
    plt.savefig(filename, dpi=150)
    plt.close()
    print(f"[Evaluation] Confusion matrix saved → {filename}")


# ─────────────────────────────────────────────
# Results Comparison Table
# ─────────────────────────────────────────────
def save_results_table(results: list, save_dir: str = "outputs"):
    """
    Save comparison table of all models.
    results: list of dicts returned by compute_metrics()
    """
    os.makedirs(save_dir, exist_ok=True)
    df = pd.DataFrame(results)
    df = df.sort_values("F1-Score", ascending=False).reset_index(drop=True)

    print("\n" + "═"*60)
    print("  MODEL COMPARISON TABLE")
    print("═"*60)
    print(df.to_string(index=False))
    print("═"*60)

    csv_path = os.path.join(save_dir, "model_comparison.csv")
    df.to_csv(csv_path, index=False)
    print(f"[Evaluation] Results table saved → {csv_path}")
    return df


# ─────────────────────────────────────────────
# Bar Chart: Model Comparison
# ─────────────────────────────────────────────
def plot_model_comparison(results: list, save_dir: str = "outputs"):
    os.makedirs(save_dir, exist_ok=True)
    df = pd.DataFrame(results)
    metrics = ["Accuracy", "Precision", "Recall", "F1-Score"]

    x = np.arange(len(df))
    width = 0.2
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

    fig, ax = plt.subplots(figsize=(12, 6))
    for i, (metric, color) in enumerate(zip(metrics, colors)):
        ax.bar(x + i * width, df[metric], width, label=metric, color=color, alpha=0.85)

    ax.set_xlabel("Model", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Sentiment Analysis Model Comparison", fontsize=14, fontweight="bold")
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(df["Model"], rotation=15, ha="right")
    ax.set_ylim(0, 1.1)
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    filename = os.path.join(save_dir, "model_comparison_chart.png")
    plt.savefig(filename, dpi=150)
    plt.close()
    print(f"[Evaluation] Comparison chart saved → {filename}")


# ─────────────────────────────────────────────
# Label Distribution Plot
# ─────────────────────────────────────────────
def plot_label_distribution(df: "pd.DataFrame", label_col: str = "label", save_dir: str = "outputs"):
    os.makedirs(save_dir, exist_ok=True)
    counts = df[label_col].value_counts()
    colors = ["#e74c3c", "#95a5a6", "#2ecc71"]

    plt.figure(figsize=(7, 5))
    bars = plt.bar(counts.index, counts.values, color=colors[:len(counts)], edgecolor="white", linewidth=1.2)
    for bar, val in zip(bars, counts.values):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1, str(val),
                 ha="center", va="bottom", fontweight="bold")
    plt.title("Sentiment Label Distribution", fontsize=13, fontweight="bold")
    plt.xlabel("Sentiment")
    plt.ylabel("Count")
    plt.tight_layout()

    filename = os.path.join(save_dir, "label_distribution.png")
    plt.savefig(filename, dpi=150)
    plt.close()
    print(f"[Evaluation] Label distribution chart saved → {filename}")


# ─────────────────────────────────────────────
# Training Loss Curve (for LSTM / BERT)
# ─────────────────────────────────────────────
def plot_training_curve(train_losses: list, val_losses: list, model_name: str, save_dir: str = "outputs"):
    os.makedirs(save_dir, exist_ok=True)
    epochs = range(1, len(train_losses) + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_losses, "b-o", label="Train Loss", markersize=5)
    if val_losses:
        plt.plot(epochs, val_losses, "r-o", label="Val Loss", markersize=5)
    plt.title(f"Training Loss Curve — {model_name}", fontsize=13, fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    filename = os.path.join(save_dir, f"loss_curve_{model_name.replace(' ', '_')}.png")
    plt.savefig(filename, dpi=150)
    plt.close()
    print(f"[Evaluation] Loss curve saved → {filename}")
