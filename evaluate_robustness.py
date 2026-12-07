
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import re
import json
import numpy as np
import pandas as pd
import app_decision as ai

from pathlib import Path
from features import feature_vector
from sklearn.metrics import accuracy_score, f1_score

OUT = Path("reports")
OUT.mkdir(exist_ok=True)

print("TRUTHGUARD AI - ROBUSTNESS TEST")

ai.load_model()

print("Existing models loaded.")

test = pd.read_csv("data/splits/test.csv")
saved = pd.read_csv("reports/all_models_test_predictions.csv")

test = test.loc[saved["original_test_row"].to_numpy()].copy()

sample = pd.concat([
    test[test.label == "fake"].sample(50, random_state=42),
    test[test.label == "real"].sample(50, random_state=42)
])

sample = sample.sample(frac=1, random_state=42)

def remove_markers(text):
    text = re.sub(r"\(\s*Reuters\s*\)", "", str(text), flags=re.I)
    text = re.sub(r"\bReuters\b", "", text, flags=re.I)
    return re.sub(r"\s+", " ", text).strip()

def predict_batch(titles, bodies):
    bert_probs = []

    combined = [
        t + " " + b
        for t, b in zip(titles, bodies)
    ]

    for i in range(0, len(combined), 8):
        enc = ai.TOKENIZER(
            combined[i:i+8],
            truncation=True,
            padding="max_length",
            max_length=ai.MAX_LENGTH,
            return_tensors="pt"
        )

        probs = ai.bert_scores(
            enc["input_ids"],
            enc["attention_mask"]
        )

        bert_probs.extend(probs.tolist())

        print("Processed:", min(i+8, len(combined)),
              "/", len(combined))

    features = np.vstack([
        feature_vector(t, b)
        for t, b in zip(titles, bodies)
    ])

    b = np.asarray(bert_probs)
    l = ai.ling_scores(features)
    f = ai.fusion_scores(b, l)

    return {
        "BERT": b,
        "Linguistic": l,
        "DecisionFusion": f
    }

titles = sample.title.fillna("").tolist()
bodies = sample.text.fillna("").tolist()

y = sample.label.to_numpy()

print("\nTesting original articles...")
original = predict_batch(titles, bodies)

print("\nTesting articles without Reuters markers...")
modified = predict_batch(
    [remove_markers(t) for t in titles],
    [remove_markers(b) for b in bodies]
)

results = []

for model in original:
    p1 = original[model]
    p2 = modified[model]

    pred1 = np.where(p1 >= 0.5, "fake", "real")
    pred2 = np.where(p2 >= 0.5, "fake", "real")

    a1 = accuracy_score(y, pred1)
    a2 = accuracy_score(y, pred2)

    results.append({
        "model": model,
        "records": len(y),
        "original_accuracy": float(a1),
        "modified_accuracy": float(a2),
        "accuracy_drop_pp": float((a1-a2)*100),
        "original_macro_f1": float(
            f1_score(y, pred1, average="macro")
        ),
        "modified_macro_f1": float(
            f1_score(y, pred2, average="macro")
        ),
        "prediction_flips": int(np.sum(pred1 != pred2)),
        "mean_probability_change": float(
            np.mean(np.abs(p1-p2))
        )
    })

report = {
    "experiment": "Reuters marker removal",
    "sample_size": 100,
    "random_seed": 42,
    "limitations": "Small internal test sample; not external validation.",
    "results": results
}

(OUT / "robustness_metrics.json").write_text(
    json.dumps(report, indent=4),
    encoding="utf-8"
)

pd.DataFrame(results).to_csv(
    OUT / "robustness_comparison.csv",
    index=False
)

print("\nROBUSTNESS RESULTS")
print(pd.DataFrame(results).to_string(index=False))

print("\nROBUSTNESS TEST COMPLETED")
print("No model training performed.")
print("Existing models preserved.")
