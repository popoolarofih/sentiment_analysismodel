# Flask Sentiment Analysis App

Brutalist Bootstrap frontend + Flask backend for the Election Sentiment Classifier.

## Setup

```bash
pip install flask nltk scikit-learn joblib numpy pandas
```

## Folder Structure

Place this `flask_app/` folder **alongside** your `sentiment_project/` folder:

```
your_project/
├── sentiment_project/
│   └── outputs/                ← trained models must be here
│       ├── model_Logistic_Regression.pkl
│       ├── model_Support_Vector_Machine.pkl
│       ├── model_Naive_Bayes.pkl
│       ├── model_BiLSTM.pt
│       ├── model_DistilBERT/
│       └── model_comparison.csv
└── flask_app/
    ├── app.py
    ├── templates/
    │   └── index.html
    └── requirements_flask.txt
```

## Run

```bash
cd flask_app
python app.py
```

Then open: http://localhost:5000

## Notes
- Traditional ML models (LR, SVM, Naive Bayes) work immediately — no GPU needed
- DistilBERT inference requires torch + transformers installed
- Models are loaded lazily and cached in memory after first use
- `Ctrl + Enter` inside the text area triggers prediction
