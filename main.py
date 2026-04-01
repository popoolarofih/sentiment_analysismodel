"""
main.py
--------
End-to-end pipeline runner for:
  "Sentiment Analysis on Election-Based Dataset"
  Oyewale Kozeem Ajibola — FUNAAB B.Sc. Computer Science 2026

Runs all models from Chapter 3:
  1. Data loading & preprocessing  (Section 3.5)
  2. Traditional ML models          (Section 3.6.1)
  3. BiLSTM deep learning model     (Section 3.6.2)
  4. DistilBERT transformer model   (Section 3.6.3)
  5. Evaluation & comparison        (Section 3.8)

Usage:
  python main.py                     # run all models
  python main.py --skip-bert         # skip BERT (faster, no GPU needed)
  python main.py --skip-lstm         # skip LSTM
  python main.py --data path/to.csv  # custom dataset
"""

import os
import sys
import argparse
import warnings
warnings.filterwarnings("ignore")

# ── Ensure project root is on path ──
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.preprocessing import prepare_data
from utils.evaluation import (
    save_results_table,
    plot_model_comparison,
    plot_label_distribution,
)
from models.traditional_ml import train_traditional_models
from models.lstm_model import train_lstm_model
from models.bert_model import train_bert_model


def parse_args():
    parser = argparse.ArgumentParser(description="Sentiment Analysis Pipeline")
    parser.add_argument("--data",       type=str, default="data/sample_tweets.csv",
                        help="Path to tweets CSV (needs 'text' and 'label' columns)")
    parser.add_argument("--output",     type=str, default="outputs",
                        help="Directory to save models, plots, and results")
    parser.add_argument("--epochs-lstm",type=int, default=10,
                        help="Training epochs for BiLSTM (default: 10)")
    parser.add_argument("--epochs-bert",type=int, default=3,
                        help="Training epochs for DistilBERT (default: 3)")
    parser.add_argument("--skip-lstm",  action="store_true", help="Skip LSTM model")
    parser.add_argument("--skip-bert",  action="store_true", help="Skip BERT model")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output, exist_ok=True)

    print("\n" + "█"*60)
    print("  SENTIMENT ANALYSIS ON ELECTION-BASED DATASET")
    print("  Author: Oyewale Kozeem Ajibola | FUNAAB 2026")
    print("█"*60)

    # ────────────────────────────────────────────
    # STEP 1: Data Preparation (Section 3.3 / 3.5)
    # ────────────────────────────────────────────
    print("\n[STEP 1] Loading and preprocessing data...")
    X_train, X_test, y_train, y_test, df = prepare_data(
        filepath=args.data,
        test_size=0.2,       # 80/20 split per Section 3.3
        random_state=42,
    )

    # Visualise label distribution
    plot_label_distribution(df, save_dir=args.output)

    all_results = []

    # ────────────────────────────────────────────
    # STEP 2: Traditional ML (Section 3.6.1)
    # ────────────────────────────────────────────
    print("\n[STEP 2] Running Traditional ML models...")
    ml_results = train_traditional_models(X_train, X_test, y_train, y_test, save_dir=args.output)
    all_results.extend(ml_results)

    # ────────────────────────────────────────────
    # STEP 3: BiLSTM (Section 3.6.2)
    # ────────────────────────────────────────────
    if not args.skip_lstm:
        print("\n[STEP 3] Running BiLSTM model...")
        lstm_result = train_lstm_model(
            X_train, X_test, y_train, y_test,
            epochs=args.epochs_lstm,
            save_dir=args.output,
        )
        all_results.append(lstm_result)
    else:
        print("\n[STEP 3] Skipping BiLSTM (--skip-lstm flag set).")

    # ────────────────────────────────────────────
    # STEP 4: DistilBERT (Section 3.6.3)
    # ────────────────────────────────────────────
    if not args.skip_bert:
        print("\n[STEP 4] Running DistilBERT transformer model...")
        bert_result = train_bert_model(
            X_train, X_test, y_train, y_test,
            epochs=args.epochs_bert,
            save_dir=args.output,
        )
        all_results.append(bert_result)
    else:
        print("\n[STEP 4] Skipping DistilBERT (--skip-bert flag set).")

    # ────────────────────────────────────────────
    # STEP 5: Results Comparison (Section 3.8)
    # ────────────────────────────────────────────
    print("\n[STEP 5] Generating comparison table and charts...")
    comparison_df = save_results_table(all_results, save_dir=args.output)
    plot_model_comparison(all_results, save_dir=args.output)

    # ── Summary ──
    best = comparison_df.iloc[0]
    print(f"\n{'█'*60}")
    print(f"  BEST MODEL: {best['Model']}")
    print(f"  Accuracy : {best['Accuracy']*100:.2f}%")
    print(f"  F1-Score : {best['F1-Score']*100:.2f}%")
    print(f"{'█'*60}")
    print(f"\n  All outputs saved to: {os.path.abspath(args.output)}/")
    print(f"  Files generated:")
    for f in sorted(os.listdir(args.output)):
        print(f"    ├── {f}")
    print()


if __name__ == "__main__":
    main()
