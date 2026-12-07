
import os
import json
import joblib
import numpy as np
import pandas as pd

from features import feature_vector, FEATURE_NAMES

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

print("=" * 55)
print("TRUTHGUARD AI - LINGUISTIC FEATURE MODEL")
print("=" * 55)

# 1. Load datasets
train_df = pd.read_csv("data/splits/train.csv")
val_df = pd.read_csv("data/splits/validation.csv")

print("\nTraining records:", len(train_df))
print("Validation records:", len(val_df))

# 2. Extract linguistic features
print("\nExtracting linguistic features...")

X_train = np.vstack([
    feature_vector(row.title, row.text)
    for row in train_df.itertuples()
])

X_val = np.vstack([
    feature_vector(row.title, row.text)
    for row in val_df.itertuples()
])

y_train = train_df["label"]
y_val = val_df["label"]

print("Training feature shape:", X_train.shape)
print("Validation feature shape:", X_val.shape)
print("Number of linguistic features:", len(FEATURE_NAMES))

# 3. Create model pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ))
])

# 4. Train model
print("\nTraining linguistic classifier...")
model.fit(X_train, y_train)

print("Training completed.")

# 5. Predictions
predictions = model.predict(X_val)
probabilities = model.predict_proba(X_val)

fake_index = list(model.classes_).index("fake")
fake_probabilities = probabilities[:, fake_index]

# 6. Metrics
accuracy = accuracy_score(y_val, predictions)

precision = precision_score(
    y_val, predictions,
    pos_label="fake",
    zero_division=0
)

recall = recall_score(
    y_val, predictions,
    pos_label="fake",
    zero_division=0
)

f1 = f1_score(
    y_val, predictions,
    pos_label="fake",
    zero_division=0
)

macro_f1 = f1_score(
    y_val, predictions,
    average="macro"
)

roc_auc = roc_auc_score(
    (y_val == "fake").astype(int),
    fake_probabilities
)

cm = confusion_matrix(
    y_val,
    predictions,
    labels=["fake", "real"]
)

print("\n========== VALIDATION RESULTS ==========")

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")
print(f"Macro F1:  {macro_f1:.4f}")
print(f"ROC-AUC:   {roc_auc:.4f}")

print("\nClassification Report:")
print(classification_report(
    y_val,
    predictions,
    labels=["fake", "real"],
    zero_division=0
))

print("Confusion Matrix:")
print(cm)

# 7. Save model
joblib.dump(
    model,
    "models/linguistic_logistic_model.joblib"
)

# 8. Save metrics
results = {
    "model": "Linguistic Features + Logistic Regression",
    "dataset": "Validation",
    "feature_names": FEATURE_NAMES,
    "accuracy": float(accuracy),
    "precision_fake": float(precision),
    "recall_fake": float(recall),
    "f1_fake": float(f1),
    "macro_f1": float(macro_f1),
    "roc_auc_fake": float(roc_auc),
    "confusion_matrix": cm.tolist()
}

with open(
    "reports/linguistic_metrics.json",
    "w"
) as file:
    json.dump(results, file, indent=4)

# 9. Save predictions
pd.DataFrame({
    "actual_label": y_val.values,
    "predicted_label": predictions,
    "probability_fake": fake_probabilities
}).to_csv(
    "reports/linguistic_validation_predictions.csv",
    index=False
)

print("\n========== SAVED FILES ==========")
print("models/linguistic_logistic_model.joblib")
print("reports/linguistic_metrics.json")
print("reports/linguistic_validation_predictions.csv")

print("\nLINGUISTIC EXPERIMENT COMPLETED!")
