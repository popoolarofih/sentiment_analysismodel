# Sentiment Analysis on Election-Based Dataset
**Author:** Oyewale Kozeem Ajibola  
**Institution:** Federal University of Agriculture, Abeokuta (FUNAAB)  
**Degree:** B.Sc. Computer Science, 2026

---

## Project Overview
This project performs sentiment analysis on election-related tweets (focused on the 2021 Japanese House of Representatives election — Liberal Democratic Party). It compares Traditional ML, Deep Learning (LSTM), and Transformer-based (BERT/DistilBERT) models.

---

## Project Structure
```
sentiment_project/
├── data/
│   └── sample_tweets.csv          # Sample dataset (replace with real data)
├── models/
│   ├── traditional_ml.py          # Logistic Regression, SVM, Naïve Bayes
│   ├── lstm_model.py              # BiLSTM deep learning model
│   └── bert_model.py              # BERT / DistilBERT fine-tuning
├── utils/
│   ├── preprocessing.py           # Text cleaning, tokenization, vectorization
│   └── evaluation.py              # Metrics: accuracy, precision, recall, F1
├── outputs/                       # Saved models, plots, results
├── notebooks/
│   └── full_pipeline.ipynb        # End-to-end Jupyter notebook
├── main.py                        # Run all models end-to-end
├── requirements.txt
└── README.md
```

---

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Add your dataset
Place your CSV file at `data/tweets.csv` with at minimum:
- `text` column — tweet content
- `label` column — sentiment (positive / negative / neutral)

A sample dataset is auto-generated if none is provided.

### 3. Run all models
```bash
python main.py
```

### 4. Or use the Jupyter Notebook
```bash
jupyter notebook notebooks/full_pipeline.ipynb
```

---

## Models Compared

| Model | Type | Vectorization |
|---|---|---|
| Logistic Regression | Traditional ML | TF-IDF |
| Support Vector Machine | Traditional ML | TF-IDF |
| Naïve Bayes | Traditional ML | TF-IDF |
| BiLSTM | Deep Learning | Word Embeddings |
| DistilBERT | Transformer | Contextual Embeddings |

---

## Evaluation Metrics
- Accuracy
- Precision (macro)
- Recall (macro)
- F1-Score (macro)
- Confusion Matrix
- Classification Report
