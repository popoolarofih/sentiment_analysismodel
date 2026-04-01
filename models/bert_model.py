"""
models/bert_model.py
---------------------
Chapter 3, Section 3.6.3 — Transformer-Based Model
Model: DistilBERT (distilbert-base-uncased)

DistilBERT is the lightweight variant of BERT that retains ~97% of
BERT's performance while being significantly faster (Section 2.5.3).
The model is fine-tuned on the election tweet dataset.

Framework: HuggingFace Transformers + PyTorch
"""

import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from tqdm import tqdm

from utils.evaluation import compute_metrics, plot_confusion_matrix, plot_training_curve

# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────
MODEL_NAME = "distilbert-base-uncased"   # DistilBERT (Section 2.5.3 / 3.6.3)
NUM_LABELS = 3                            # negative, neutral, positive
ID2LABEL = {0: "negative", 1: "neutral", 2: "positive"}
LABEL2ID = {"negative": 0, "neutral": 1, "positive": 2}


# ─────────────────────────────────────────────
# Dataset Class
# ─────────────────────────────────────────────
class TweetBERTDataset(Dataset):
    def __init__(self, texts: np.ndarray, labels: np.ndarray, tokenizer, max_len: int = 128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            str(self.texts[idx]),
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids":      encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels":         torch.tensor(self.labels[idx], dtype=torch.long),
        }


# ─────────────────────────────────────────────
# Training Loop (one epoch)
# ─────────────────────────────────────────────
def train_epoch(model, loader, optimizer, scheduler, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    loop = tqdm(loader, desc="  Training", leave=False)
    for batch in loop:
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["labels"].to(device)

        optimizer.zero_grad()
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        preds = outputs.logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        loop.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / len(loader), correct / total


# ─────────────────────────────────────────────
# Evaluation Loop
# ─────────────────────────────────────────────
def evaluate_epoch(model, loader, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            total_loss += outputs.loss.item()
            preds = outputs.logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    return total_loss / len(loader), correct / total, all_preds, all_labels


# ─────────────────────────────────────────────
# Main Training Function
# ─────────────────────────────────────────────
def train_bert_model(
    X_train: np.ndarray,
    X_test:  np.ndarray,
    y_train: np.ndarray,
    y_test:  np.ndarray,
    epochs:      int   = 3,
    batch_size:  int   = 16,
    lr:          float = 2e-5,
    max_len:     int   = 128,
    save_dir:    str   = "outputs",
    model_name:  str   = MODEL_NAME,
) -> dict:
    os.makedirs(save_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"  TRANSFORMER MODEL — DistilBERT (fine-tuned)")
    print(f"  Base model: {model_name}")
    print(f"  Device    : {device}")
    print(f"{'='*60}")

    # ── Load tokenizer and model ──
    print(f"[BERT] Loading tokenizer and model: {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=NUM_LABELS,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    ).to(device)

    # ── Datasets and loaders ──
    train_dataset = TweetBERTDataset(X_train, y_train, tokenizer, max_len)
    test_dataset  = TweetBERTDataset(X_test,  y_test,  tokenizer, max_len)
    train_loader  = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader   = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False)

    # ── Optimizer + Scheduler ──
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps,
    )

    train_losses, val_losses = [], []

    print(f"\n[BERT] Fine-tuning for {epochs} epochs...")
    for epoch in range(1, epochs + 1):
        print(f"\n  Epoch {epoch}/{epochs}")
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, scheduler, device)
        val_loss, val_acc, _, _ = evaluate_epoch(model, test_loader, device)
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"  Val Loss  : {val_loss:.4f}   | Val Acc  : {val_acc:.4f}")

    # ── Final Evaluation ──
    _, _, y_pred, y_true = evaluate_epoch(model, test_loader, device)
    metrics = compute_metrics(y_true, y_pred, model_name="DistilBERT")
    plot_confusion_matrix(y_true, y_pred, model_name="DistilBERT", save_dir=save_dir)
    plot_training_curve(train_losses, val_losses, model_name="DistilBERT", save_dir=save_dir)

    # ── Save model + tokenizer ──
    bert_save_path = os.path.join(save_dir, "model_DistilBERT")
    model.save_pretrained(bert_save_path)
    tokenizer.save_pretrained(bert_save_path)
    print(f"[BERT] Model and tokenizer saved → {bert_save_path}/")

    return metrics


# ─────────────────────────────────────────────
# Inference on new text
# ─────────────────────────────────────────────
def predict_bert(text: str, model_dir: str = "outputs/model_DistilBERT") -> str:
    """Load fine-tuned DistilBERT and predict sentiment for a single tweet."""
    from utils.preprocessing import preprocess_text
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    model.eval()

    clean = preprocess_text(text)
    enc = tokenizer(clean, return_tensors="pt", truncation=True, max_length=128, padding=True)
    with torch.no_grad():
        logits = model(**{k: v.to(device) for k, v in enc.items()}).logits
    pred = logits.argmax(dim=1).item()
    return ID2LABEL[pred]


if __name__ == "__main__":
    from utils.preprocessing import prepare_data
    X_train, X_test, y_train, y_test, df = prepare_data()
    train_bert_model(X_train, X_test, y_train, y_test, epochs=2)
