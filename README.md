# TruthGuard AI — Explainable Transformer-Based Fake News Detection

A local Flask application for an academic NLP project. It combines BERT contextual representations with engineered linguistic features, compares classical baselines, and provides token-occlusion explanations.

## Important research limitation
This system classifies linguistic patterns learned from its training dataset. It does **not** independently verify claims against authoritative sources and must not be described as a fact-checking authority. The displayed score is a model probability, not the probability that a claim is objectively true.

## 1. Environment

Recommended: Python 3.10 or 3.11. A GPU is helpful but not mandatory. First create and activate a virtual environment:

### Windows PowerShell
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### macOS / Linux
```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The first training run downloads `bert-base-uncased` from Hugging Face, so internet access is needed once unless the model is already cached.

## 2. Dataset

Use a properly licensed, documented dataset such as the ISOT Fake News dataset, subject to checking its source, terms, label definitions and provenance. Obtain the CSV files from the dataset's official/research distribution. Do not assume every item labelled "fake" is objectively false.

Place the data in `data/` and create `data/news.csv` with these columns:

- `title` — headline (may be blank)
- `text` — article body
- `label` — `fake` or `real` (also accepts 0/1 if 0=fake and 1=real)

Example:
```csv
title,text,label
"Example headline","Example article body...",real
"Another headline","Another article body...",fake
```

If the source provides separate Fake and True CSV files, combine them into `news.csv` and add the `label` column accordingly. Remove duplicate articles and inspect class balance before training. Keep the original data and record its source in your report.

## 3. Train and evaluate

```bash
python train.py --data data/news.csv --epochs 2 --batch-size 8 --max-length 256
```

For a CPU-only computer:
```bash
python train.py --data data/news.csv --epochs 1 --batch-size 2 --max-length 128
```

The script:
- cleans and validates records;
- makes a stratified train/validation/test split;
- trains TF-IDF + Logistic Regression and linguistic-feature Logistic Regression baselines;
- fine-tunes BERT with a fused linguistic-feature branch;
- saves the best model and tokenizer;
- writes `reports/metrics.json` and `reports/test_predictions.csv`.

Do not report results until training has completed. Use the held-out test set only for final evaluation.

## 4. Run the localhost application

```bash
python app.py
```
Open `http://127.0.0.1:5000` in your browser. Stop the server with Ctrl+C.

## 5. Project structure

```text
truthguard_ai/
├── app.py
├── train.py
├── model.py
├── features.py
├── requirements.txt
├── data/
│   └── news.csv                 # add your licensed dataset
├── models/                      # generated after training
├── reports/                     # generated after training
├── templates/
│   └── index.html
└── static/
    ├── css/style.css
    └── js/app.js
```

## 6. Academic experiments to report

1. TF-IDF + Logistic Regression.
2. Linguistic features + Logistic Regression.
3. BERT-only ablation (recommended additional experiment).
4. BERT + linguistic feature fusion (proposed model).

Report accuracy, precision, recall, F1 (macro and per-class), confusion matrix and ROC-AUC where applicable. Compare all models on the same held-out test records. Include class-wise results and limitations.

## 7. Explainability

The web application uses token occlusion: it masks selected words and observes how the model score changes. This is a model-behaviour explanation, not proof that a word is inherently deceptive. The linguistic feature vector is also shown for transparency.

## 8. Troubleshooting

- `Model not found`: train the model first using `train.py`.
- Hugging Face download errors: check internet/proxy access and retry.
- Out of memory: reduce `--batch-size` to 2 and `--max-length` to 128.
- Windows multiprocessing issues: this project uses a straightforward single-process data loader.
- Very high test scores: investigate duplicate leakage, source/publisher leakage, time leakage and dataset artifacts before interpreting performance.
