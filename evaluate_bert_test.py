
import os
import json
import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from transformers import AutoTokenizer
from bert_model import BertFakeNewsClassifier
from train_bert import NewsDataset


print("=" * 60)
print("TRUTHGUARD AI - INDEPENDENT BERT TEST EVALUATION")
print("=" * 60)

device = torch.device("cpu")
torch.set_num_threads(min(4, os.cpu_count() or 1))

# Load untouched test dataset
test_df = pd.read_csv("data/splits/test.csv")

print("\nTest articles:", len(test_df))

# Load saved checkpoint
checkpoint = torch.load(
    "models/bert_only_model.pt",
    map_location=device
)

max_length = checkpoint["max_length"]
model_name = checkpoint["model_name"]

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    "models/bert_tokenizer"
)

# Prepare test dataset
test_dataset = NewsDataset(
    test_df,
    tokenizer,
    max_length
)

test_loader = DataLoader(
    test_dataset,
    batch_size=4,
    shuffle=False,
    num_workers=0
)

# Reconstruct trained model
model = BertFakeNewsClassifier(
    model_name=model_name
).to(device)

model.load_state_dict(checkpoint["state_dict"])
model.eval()

print("\nSaved BERT checkpoint loaded successfully.")

actual = []
predicted = []
fake_probabilities = []

# Inference only: no training
with torch.no_grad():

    for batch in test_loader:

        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        labels = batch["labels"].numpy()

        logits = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        probabilities = torch.softmax(logits, dim=1)

        predictions = torch.argmax(
            probabilities, dim=1
        )

        actual.extend(labels.tolist())

        predicted.extend(
            predictions.cpu().numpy().tolist()
        )

        fake_probabilities.extend(
            probabilities[:, 0].cpu().numpy().tolist()
        )

# Calculate metrics
accuracy = accuracy_score(actual, predicted)

precision = precision_score(
    actual, predicted,
    pos_label=0,
    zero_division=0
)

recall = recall_score(
    actual, predicted,
    pos_label=0,
    zero_division=0
)

f1 = f1_score(
    actual, predicted,
    pos_label=0,
    zero_division=0
)

macro_f1 = f1_score(
    actual, predicted,
    average="macro",
    zero_division=0
)

roc_auc = roc_auc_score(
    np.array(actual) == 0,
    fake_probabilities
)

cm = confusion_matrix(
    actual,
    predicted,
    labels=[0, 1]
)

report = classification_report(
    actual,
    predicted,
    labels=[0, 1],
    target_names=["fake", "real"],
    output_dict=True,
    zero_division=0
)

print("\n========== FINAL TEST RESULTS ==========")

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")
print(f"Macro F1:  {macro_f1:.4f}")
print(f"ROC-AUC:   {roc_auc:.4f}")

print("\nClassification Report:")
print(classification_report(
    actual,
    predicted,
    labels=[0, 1],
    target_names=["fake", "real"],
    zero_division=0
))

print("\nConfusion Matrix:")
print(cm)

# Save results
os.makedirs("reports", exist_ok=True)

results = {
    "model": "BERT-base-uncased",
    "evaluation": "Independent Test",
    "test_records": len(test_df),
    "accuracy": float(accuracy),
    "precision_fake": float(precision),
    "recall_fake": float(recall),
    "f1_fake": float(f1),
    "macro_f1": float(macro_f1),
    "roc_auc_fake": float(roc_auc),
    "confusion_matrix": cm.tolist(),
    "classification_report": report
}

with open(
    "reports/bert_test_metrics.json", "w"
) as file:
    json.dump(results, file, indent=4)

pd.DataFrame({
    "actual_label": [
        "fake" if x == 0 else "real"
        for x in actual
    ],
    "predicted_label": [
        "fake" if x == 0 else "real"
        for x in predicted
    ],
    "probability_fake": fake_probabilities
}).to_csv(
    "reports/bert_test_predictions.csv",
    index=False
)

print("\n========== TEST EVALUATION SAVED ==========")
print("reports/bert_test_metrics.json")
print("reports/bert_test_predictions.csv")
