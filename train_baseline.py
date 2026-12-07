
import os
import json
import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

print("=" * 55)
print("TRUTHGUARD AI - BASELINE MODEL TRAINING")
print("=" * 55)

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

# 1. Load datasets
print("\nLoading datasets...")

train_df = pd.read_csv("data/splits/train.csv")
val_df = pd.read_csv("data/splits/validation.csv")

# 2. Combine headline and article text
train_text = (
    train_df["title"].fillna("") + " " +
    train_df["text"].fillna("")
)

val_text = (
    val_df["title"].fillna("") + " " +
    val_df["text"].fillna("")
)

y_train = train_df["label"]
y_val = val_df["label"]

print("Training records:", len(train_df))
print("Validation records:", len(val_df))

# 3. TF-IDF feature extraction
print("\nExtracting TF-IDF features...")

vectorizer = TfidfVectorizer(
    max_features=50000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    stop_words="english",
    sublinear_tf=True
)

X_train = vectorizer.fit_transform(train_text)
X_val = vectorizer.transform(val_text)

print("Training feature shape:", X_train.shape)
print("Validation feature shape:", X_val.shape)

# 4. Train Logistic Regression
print("\nTraining Logistic Regression...")

model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42,
    solver="liblinear"
)

model.fit(X_train, y_train)

print("Training completed.")

# 5. Validation predictions
print("\nEvaluating on validation dataset...")

predictions = model.predict(X_val)

classes = list(model.classes_)
real_index = classes.index("real")

probabilities = model.predict_proba(X_val)[:, real_index]

# 6. Calculate performance metrics
accuracy = accuracy_score(y_val, predictions)

precision = precision_score(
    y_val, predictions,
    pos_label="fake"
)

recall = recall_score(
    y_val, predictions,
    pos_label="fake"
)

f1 = f1_score(
    y_val, predictions,
    pos_label="fake"
)

macro_f1 = f1_score(
    y_val, predictions,
    average="macro"
)

roc_auc = roc_auc_score(
    (y_val == "real").astype(int),
    probabilities
)

print("\n========== VALIDATION RESULTS ==========")

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f} (fake class)")
print(f"Recall:    {recall:.4f} (fake class)")
print(f"F1-score:  {f1:.4f} (fake class)")
print(f"Macro F1:  {macro_f1:.4f}")
print(f"ROC-AUC:   {roc_auc:.4f}")

print("\nClassification Report:")

report = classification_report(
    y_val,
    predictions,
    labels=["fake", "real"],
    output_dict=True,
    zero_division=0
)

print(
    classification_report(
        y_val,
        predictions,
        labels=["fake", "real"],
        zero_division=0
    )
)

# 7. Confusion matrix
cm = confusion_matrix(
    y_val,
    predictions,
    labels=["fake", "real"]
)

print("Confusion Matrix:")
print(cm)

# 8. Save trained model and vectorizer
joblib.dump(model, "models/tfidf_logistic_model.joblib")
joblib.dump(vectorizer, "models/tfidf_vectorizer.joblib")

# 9. Save validation metrics
metrics = {
    "model": "TF-IDF + Logistic Regression",
    "dataset": "Validation",
    "accuracy": float(accuracy),
    "precision_fake": float(precision),
    "recall_fake": float(recall),
    "f1_fake": float(f1),
    "macro_f1": float(macro_f1),
    "roc_auc_real": float(roc_auc),
    "confusion_matrix": cm.tolist(),
    "classification_report": report
}

with open("reports/baseline_metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)

# 10. Save validation predictions
results = pd.DataFrame({
    "actual_label": y_val.values,
    "predicted_label": predictions,
    "probability_real": probabilities
})

results.to_csv(
    "reports/baseline_validation_predictions.csv",
    index=False
)

print("\n========== SAVED FILES ==========")
print("models/tfidf_logistic_model.joblib")
print("models/tfidf_vectorizer.joblib")
print("reports/baseline_metrics.json")
print("reports/baseline_validation_predictions.csv")

print("\nBASELINE EXPERIMENT COMPLETED SUCCESSFULLY!")
