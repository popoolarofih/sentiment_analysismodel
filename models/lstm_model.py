"""
models/lstm_model.py
---------------------
Chapter 3, Section 3.6.2 — Deep Learning Model
Architecture: Bidirectional LSTM (BiLSTM)

The BiLSTM processes tweet sequences in both forward and backward 
directions, capturing richer context as described in Section 2.5.1.

Framework: PyTorch
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from collections import Counter

from utils.evaluation import compute_metrics, plot_confusion_matrix, plot_training_curve

# ─────────────────────────────────────────────
# Vocabulary Builder
# ─────────────────────────────────────────────
class Vocabulary:
    def __init__(self, max_vocab: int = 15000):
        self.max_vocab = max_vocab
        self.word2idx = {"<PAD>": 0, "<UNK>": 1}
        self.idx2word = {0: "<PAD>", 1: "<UNK>"}
        self.vocab_size = 2

    def build(self, texts: list):
        counter = Counter()
        for text in texts:
            counter.update(text.split())
        most_common = counter.most_common(self.max_vocab - 2)
        for word, _ in most_common:
            idx = len(self.word2idx)
            self.word2idx[word] = idx
            self.idx2word[idx] = word
        self.vocab_size = len(self.word2idx)
        print(f"[LSTM] Vocabulary size: {self.vocab_size}")

    def encode(self, text: str, max_len: int = 64) -> list:
        tokens = text.split()[:max_len]
        ids = [self.word2idx.get(t, 1) for t in tokens]
        # Pad to max_len
        ids += [0] * (max_len - len(ids))
        return ids


# ─────────────────────────────────────────────
# PyTorch Dataset
# ─────────────────────────────────────────────
class TweetDataset(Dataset):
    def __init__(self, texts: np.ndarray, labels: np.ndarray, vocab: Vocabulary, max_len: int = 64):
        self.encodings = [vocab.encode(t, max_len) for t in texts]
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.encodings[idx], dtype=torch.long),
            torch.tensor(self.labels[idx], dtype=torch.long),
        )


# ─────────────────────────────────────────────
# BiLSTM Model Architecture (Section 3.6.2)
# ─────────────────────────────────────────────
class BiLSTMClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        num_layers: int = 2,
        num_classes: int = 3,
        dropout: float = 0.4,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,    # BiLSTM: forward + backward
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)  # *2 for bidirectional

    def forward(self, x):
        embedded = self.dropout(self.embedding(x))
        lstm_out, (hidden, _) = self.lstm(embedded)
        # Concatenate last forward and backward hidden states
        hidden_fwd = hidden[-2]   # last layer, forward
        hidden_bwd = hidden[-1]   # last layer, backward
        combined = torch.cat((hidden_fwd, hidden_bwd), dim=1)
        out = self.fc(self.dropout(combined))
        return out


# ─────────────────────────────────────────────
# Training Loop
# ─────────────────────────────────────────────
def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, correct = 0, 0
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()
        correct += (outputs.argmax(dim=1) == y_batch).sum().item()
    return total_loss / len(loader), correct / len(loader.dataset)


def evaluate_epoch(model, loader, criterion, device):
    model.eval()
    total_loss, correct = 0, 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            total_loss += loss.item()
            preds = outputs.argmax(dim=1)
            correct += (preds == y_batch).sum().item()
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y_batch.cpu().numpy())
    return total_loss / len(loader), correct / len(loader.dataset), all_preds, all_labels


# ─────────────────────────────────────────────
# Main Training Function
# ─────────────────────────────────────────────
def train_lstm_model(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    epochs: int = 10,
    batch_size: int = 32,
    lr: float = 1e-3,
    max_len: int = 64,
    save_dir: str = "outputs",
) -> dict:
    os.makedirs(save_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"  DEEP LEARNING MODEL — Bidirectional LSTM (BiLSTM)")
    print(f"  Device: {device}")
    print(f"{'='*60}")

    # Build vocabulary
    vocab = Vocabulary(max_vocab=15000)
    vocab.build(list(X_train))

    # Datasets and loaders
    train_dataset = TweetDataset(X_train, y_train, vocab, max_len)
    test_dataset  = TweetDataset(X_test,  y_test,  vocab, max_len)
    train_loader  = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader   = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False)

    # Model
    model = BiLSTMClassifier(vocab_size=vocab.vocab_size).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)

    train_losses, val_losses = [], []

    print(f"\n[BiLSTM] Training for {epochs} epochs...")
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc, _, _ = evaluate_epoch(model, test_loader, criterion, device)
        scheduler.step()
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        print(f"  Epoch {epoch:02d}/{epochs} | Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")

    # Final evaluation
    _, _, y_pred, y_true = evaluate_epoch(model, test_loader, criterion, device)
    metrics = compute_metrics(y_true, y_pred, model_name="BiLSTM")
    plot_confusion_matrix(y_true, y_pred, model_name="BiLSTM", save_dir=save_dir)
    plot_training_curve(train_losses, val_losses, model_name="BiLSTM", save_dir=save_dir)

    # Save model
    model_path = os.path.join(save_dir, "model_BiLSTM.pt")
    torch.save({"model_state": model.state_dict(), "vocab": vocab.word2idx}, model_path)
    print(f"[BiLSTM] Model saved → {model_path}")

    return metrics


if __name__ == "__main__":
    from utils.preprocessing import prepare_data
    X_train, X_test, y_train, y_test, df = prepare_data()
    train_lstm_model(X_train, X_test, y_train, y_test, epochs=5)
