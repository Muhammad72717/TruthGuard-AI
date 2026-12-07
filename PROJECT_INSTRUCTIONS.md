# TruthGuard AI - Complete Project Instructions

## Project Title

An Explainable Transformer-Based Framework for Fake
News Detection Using Contextual Text Representations
and Linguistic Features.

## 1. Opening the project

Open the truthguard_ai folder in Visual Studio Code.
Open a PowerShell terminal.

Activate the existing virtual environment:

    .\venv\Scripts\Activate.ps1

If it is already activated, skip this command.

## 2. Starting the application

Run:

    python app_decision.py

The existing trained models will be loaded.
No model training is required.

## 3. Application links

News Detector:
http://127.0.0.1:5000

Research Analytics Dashboard:
http://127.0.0.1:5000/analytics

The server must be running before opening either URL.

## 4. Using the News Detector

1. Open the News Detector URL.
2. Enter the headline.
3. Paste the article content.
4. Click Analyse article.
5. Review the predicted class and model score.
6. Review influential words and linguistic contributions.
7. Review the decision fusion contributions.

Sample inputs are available in DEMO_ARTICLES.md.

## 5. Using the Research Dashboard

1. Open the Research Analytics URL.
2. Review model performance.
3. Review robustness results.
4. Filter the research figures by category.
5. Click any figure to enlarge it.
6. Download figures using the Download PNG button.

## 6. Stopping the application

Press Ctrl+C in the terminal running the server.

## 7. Research results

Final filtered test records: 5793.

TF-IDF accuracy: 98.74%.
Linguistic classifier accuracy: 86.17%.
BERT accuracy: 99.95%.
Decision fusion accuracy: 99.95%.

The proposed model matches BERT test accuracy.
It does not demonstrate superior test accuracy.

## 8. Model files

models/bert_only_model.pt
models/bert_tokenizer/
models/linguistic_logistic_model.joblib
models/decision_fusion_model.joblib
models/tfidf_logistic_model.joblib
models/tfidf_vectorizer.joblib

Do not delete or retrain these models for demonstration.

## 9. Research files

reports/all_models_test_metrics.json
reports/all_models_test_predictions.csv
reports/final_model_comparison.csv
reports/robustness_metrics.json
reports/robustness_comparison.csv
reports/split_integrity_audit.json
reports/figures/

## 10. Optional research commands

Evaluate existing models:

    python evaluate_all_models.py

Regenerate research figures:

    python generate_research_figures.py

Repeat robustness experiment:

    python evaluate_robustness.py

Audit dataset splits:

    python audit_split_integrity.py

These commands are not necessary for launching the app.

## 11. Troubleshooting

Website not opening:
Ensure app_decision.py is running.

Port 5000 already in use:
Stop the other running server before starting again.

Old interface appearing:
Press Ctrl+F5 in the browser.

Model not found:
Check that the models folder is intact and that the
terminal is opened inside truthguard_ai.

Slow internet:
The application uses local models and offline assets.
Model files and the cached BERT configuration must
remain available.

Flask development server warning:
This is not a prediction error. Waitress can be used
instead, if already installed and configured.

## 12. Research limitations

The application predicts learned textual patterns.
It does not independently verify factual claims.

The dataset has substantial publisher-label association.
The 100-article marker-removal experiment does not prove
external generalization.

Model probabilities are not guaranteed to be calibrated
probabilities of factual truth.

## 13. Recommended demonstration sequence

1. Start the server.
2. Open the News Detector.
3. Test an actual dataset article.
4. Explain the prediction and linguistic features.
5. Show the fusion contribution analysis.
6. Open the Research Analytics Dashboard.
7. Explain model comparisons and confusion matrices.
8. Show the robustness experiment.
9. Discuss limitations.