<div align="center">

# 🛡️ TruthGuard AI

### Explainable Transformer-Based Fake News Detection System

**Detect • Analyse • Explain**

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![BERT](https://img.shields.io/badge/BERT-Transformers-yellow?style=for-the-badge)
![Flask](https://img.shields.io/badge/Flask-000000?style=for-the-badge&logo=flask)
![Scikit Learn](https://img.shields.io/badge/Scikit_Learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![XAI](https://img.shields.io/badge/Explainable_AI-6366F1?style=for-the-badge)

**Natural Language Processing | Machine Learning | Deep Learning | Explainable AI**

</div>

---

## 📌 Project Overview

TruthGuard AI is an explainable NLP-based fake news
detection system that combines transformer-based
contextual representations and engineered linguistic
features to classify news articles as REAL or FAKE.

The framework integrates a fine-tuned BERT model,
traditional machine learning classifiers and
decision-level fusion with an interactive web application.

## 🎯 Project Objectives

- Implement transformer-based fake news classification.
- Extract meaningful linguistic features.
- Compare traditional and deep learning approaches.
- Integrate contextual and linguistic predictions.
- Explain model decisions using interpretable methods.
- Investigate model robustness and dataset bias.
- Develop an interactive research dashboard.

## ✨ Key Features

- Fine-tuned BERT contextual classifier.
- TF-IDF and Logistic Regression baseline.
- Twelve engineered linguistic features.
- Decision-level hybrid fusion.
- Token occlusion explanations.
- Linguistic feature contribution analysis.
- Model confidence visualization.
- Comparative research analytics.
- Confusion matrices and ROC curves.
- Publisher-marker robustness testing.
- Responsive web interface.

## 🖥️ Application Screenshots

### 1. News Detector Homepage

![Homepage](screenshots/homepage.png)

### 2. Fake News Classification

![Prediction](screenshots/prediction.png)

### 3. Explainable AI

![Explainability](screenshots/explainability.png)

### 4. Research Analytics Dashboard

![Dashboard](screenshots/dashboard.png)

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[News Headline and Article] --> B[Text Preprocessing]

    B --> C[BERT Tokenizer]
    B --> D[Linguistic Feature Extraction]
    B --> E[TF-IDF Vectorization]

    C --> F[Fine-Tuned BERT]
    D --> G[Logistic Regression]
    E --> H[TF-IDF Baseline]

    F --> I[BERT Class Probability]
    G --> J[Linguistic Class Probability]

    I --> K[Decision-Level Fusion]
    J --> K

    K --> L[Fake or Real Prediction]

    F --> M[Token Occlusion]
    G --> N[Linguistic Contributions]
    K --> O[Fusion Contributions]

    L --> P[Flask Web Application]
    M --> P
    N --> P
    O --> P

    H --> Q[Comparative Evaluation]
    F --> Q
    G --> Q
    K --> Q

    Q --> R[Research Analytics Dashboard]
```

## 📊 Experimental Results

Evaluation on 5,793 filtered held-out test records.

| Model | Accuracy | Precision | Recall | Macro F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| TF-IDF + LR | 98.74% | 99.19% | 98.01% | 98.73% | 0.999036 |
| Linguistic + LR | 86.17% | 85.60% | 83.41% | 86.01% | 0.930696 |
| BERT | 99.95% | 99.92% | 99.96% | 99.95% | 0.999988 |
| Decision Fusion | 99.95% | 99.92% | 99.96% | 99.95% | 0.999942 |

Precision and recall refer to the FAKE class.

The proposed decision-fusion model matched BERT's
reported test accuracy and macro F1, while incorporating
an additional linguistic prediction stream.

It did not outperform standalone BERT on these metrics.

### Accuracy Comparison

![Accuracy](reports/figures/01_accuracy_comparison.png)

### ROC Curves

![ROC](reports/figures/04_roc_curves.png)

### Fusion Confusion Matrix

![Confusion Matrix](reports/figures/03_confusion_matrix_DecisionFusion.png)

## 🔍 Explainable Artificial Intelligence

TruthGuard AI provides three complementary forms
of model interpretation:

### Contextual Explanation

Token occlusion measures changes in model predictions
when selected textual segments are masked.

### Linguistic Explanation

Engineered linguistic features provide insight into
writing style, punctuation, sentiment and text structure.

### Fusion Explanation

The decision-level meta-classifier exposes the
contributions of the BERT and linguistic prediction streams.

These explanations describe model behaviour rather than
independently proving whether a news claim is true.

## 🧪 Robustness Evaluation

A paired Reuters-marker-removal experiment was conducted
using 100 existing test articles.

| Model | Original Accuracy | Modified Accuracy | Prediction Flips |
|---|---:|---:|---:|
| BERT | 100% | 100% | 0 |
| Linguistic | 86% | 86% | 0 |
| Decision Fusion | 100% | 100% | 0 |

This experiment evaluates sensitivity to one specific
text modification and does not establish external
or cross-source generalization.

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core development |
| PyTorch | Deep learning |
| BERT | Contextual text representations |
| Hugging Face Transformers | Transformer implementation |
| Scikit-learn | Machine learning classifiers |
| Pandas | Dataset processing |
| NumPy | Numerical operations |
| Matplotlib | Research visualizations |
| Flask | Web application |
| Waitress | WSGI application server |
| HTML, CSS, JavaScript | User interface |

## 📁 Project Structure

```text
TruthGuard-AI/
├── app_decision.py
├── bert_model.py
├── features.py
├── prepare_dataset.py
├── split_dataset.py
├── train_baseline.py
├── train_linguistic.py
├── train_bert.py
├── train_decision_fusion.py
├── evaluate_all_models.py
├── evaluate_robustness.py
├── generate_research_figures.py
├── audit_split_integrity.py
├── requirements.txt
├── PROJECT_INSTRUCTIONS.md
├── templates/
├── static/
├── screenshots/
├── reports/
└── README.md
```

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/Muhammad72717/TruthGuard-AI.git
cd TruthGuard-AI
```

Create a virtual environment:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install -r requirements.txt
pip install waitress
```

### Dataset and Model Requirements

The original datasets and trained model checkpoints
are excluded from this public repository.

Before running inference, obtain the required dataset
under its applicable usage terms and train the models,
or restore compatible existing model artifacts.

Review PROJECT_INSTRUCTIONS.md and the training scripts
for the expected file paths and configurations.

## 🚀 Running the Application

Once all required trained models are available:

```powershell
python app_decision.py
```

### Application URLs

| Page | URL |
|---|---|
| News Detector | http://127.0.0.1:5000 |
| Research Analytics | http://127.0.0.1:5000/analytics |

The application runs locally and does not require
model retraining during normal inference.

## ⚠️ Research Limitations

- The dataset contains strong publisher-label associations.
- High internal test accuracy does not guarantee
  real-world fake news detection performance.
- External and cross-source generalization require
  additional evaluation.
- Model confidence is not a verified probability of
  factual truth.
- The application is a research prototype, not an
  independent fact-checking service.

## 🔮 Future Work

- Cross-source and cross-topic evaluation.
- External dataset validation.
- Retrieval-augmented claim verification.
- Multilingual fake news detection.
- Improved probability calibration.
- Explanation faithfulness evaluation.

## 👨‍💻 Project Contributors

- Muhammad Murtaza
- Izaz Akbar

**University of Engineering and Technology, Mardan**

Natural Language Processing — Semester 7 Project

## 📬 Connect

GitHub: [Muhammad72717](https://github.com/Muhammad72717)

---

<div align="center">

### TruthGuard AI

**Combining Natural Language Processing, Machine Learning and Explainable AI**

⭐ Star this repository if you find the project interesting.

</div>
