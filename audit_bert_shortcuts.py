
import os
import json
import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from bert_model import BertFakeNewsClassifier
from train_bert import NewsDataset


print("=" * 60)
print("TRUTHGUARD AI - BERT SHORTCUT INVESTIGATION")
print("=" * 60)

device = torch.device("cpu")
torch.set_num_threads(min(4, os.cpu_count() or 1))

# Load untouched test dataset
test_df = pd.read_csv("data/splits/test.csv")

# Load trained checkpoint
checkpoint = torch.load(
    "models/bert_only_model.pt",
    map_location=device
)

tokenizer = AutoTokenizer.from_pretrained(
    "models/bert_tokenizer"
)

model = BertFakeNewsClassifier(
    model_name=checkpoint["model_name"]
).to(device)

model.load_state_dict(checkpoint["state_dict"])
model.eval()

max_length = checkpoint["max_length"]


def evaluate_variant(dataframe, variant):

    dataset = NewsDataset(
        dataframe,
        tokenizer,
        max_length
    )

    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=False,
        num_workers=0
    )

    actual = []
    predictions = []
    fake_probabilities = []

    with torch.no_grad():

        for batch in loader:

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            labels = batch["labels"].numpy()

            logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            probs = torch.softmax(logits, dim=1)

            predicted = torch.argmax(
                probs, dim=1
            )

            actual.extend(labels.tolist())

            predictions.extend(
                predicted.cpu().numpy().tolist()
            )

            fake_probabilities.extend(
                probs[:, 0].cpu().numpy().tolist()
            )

    results = {
        "variant": variant,
        "accuracy": float(
            accuracy_score(actual, predictions)
        ),
        "precision_fake": float(
            precision_score(
                actual, predictions,
                pos_label=0,
                zero_division=0
            )
        ),
        "recall_fake": float(
            recall_score(
                actual, predictions,
                pos_label=0,
                zero_division=0
            )
        ),
        "f1_fake": float(
            f1_score(
                actual, predictions,
                pos_label=0,
                zero_division=0
            )
        ),
        "macro_f1": float(
            f1_score(
                actual, predictions,
                average="macro",
                zero_division=0
            )
        ),
        "roc_auc_fake": float(
            roc_auc_score(
                np.array(actual) == 0,
                fake_probabilities
            )
        )
    }

    return results


# 1. Full article
full_df = test_df.copy()

# 2. Headline only
title_df = test_df.copy()
title_df["text"] = ""

# 3. Article body only
body_df = test_df.copy()
body_df["title"] = ""

print("\nRunning full article evaluation...")
full_results = evaluate_variant(
    full_df, "Full Article"
)

print("\nRunning headline-only evaluation...")
title_results = evaluate_variant(
    title_df, "Headline Only"
)

print("\nRunning body-only evaluation...")
body_results = evaluate_variant(
    body_df, "Body Only"
)

results = [
    full_results,
    title_results,
    body_results
]

print("\n========== SHORTCUT INVESTIGATION ==========")

for result in results:

    print("\n", result["variant"])

    print(
        "Accuracy:",
        round(result["accuracy"], 4)
    )

    print(
        "Macro F1:",
        round(result["macro_f1"], 4)
    )

    print(
        "ROC-AUC:",
        round(result["roc_auc_fake"], 4)
    )

os.makedirs("reports", exist_ok=True)

with open(
    "reports/bert_shortcut_audit.json",
    "w"
) as file:

    json.dump(results, file, indent=4)

pd.DataFrame(results).to_csv(
    "reports/bert_shortcut_audit.csv",
    index=False
)

print("\nShortcut investigation completed.")
print("Saved: reports/bert_shortcut_audit.json")
print("Saved: reports/bert_shortcut_audit.csv")
