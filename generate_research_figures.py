from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_recall_curve,
    average_precision_score
)

REPORTS = Path("reports")
OUT = REPORTS / "figures"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    REPORTS / "all_models_test_predictions.csv"
)

models = {
    "TFIDF": "TF-IDF + LR",
    "Linguistic": "Linguistic + LR",
    "BERT": "BERT",
    "DecisionFusion": "Proposed Fusion"
}

colors = ["#64748b", "#0d9488", "#2563eb", "#7c3aed"]

y = df["actual_label"].to_numpy()
y_binary = (y == "fake").astype(int)

assert set(y) == {"fake", "real"}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150
})

def save(fig, name):
    fig.savefig(
        OUT / f"{name}.png",
        dpi=300,
        bbox_inches="tight"
    )
    fig.savefig(
        OUT / f"{name}.pdf",
        bbox_inches="tight"
    )
    plt.close(fig)
    print("Generated:", name)

results = []

for key, name in models.items():

    pred = df[f"{key}_prediction"]
    prob = df[f"{key}_probability_fake"]

    results.append({
        "Model": name,
        "Records": len(df),
        "Accuracy": accuracy_score(y, pred),
        "Precision": precision_score(
            y, pred, pos_label="fake"
        ),
        "Recall": recall_score(
            y, pred, pos_label="fake"
        ),
        "Fake F1": f1_score(
            y, pred, pos_label="fake"
        ),
        "Macro F1": f1_score(
            y, pred, average="macro"
        ),
        "ROC-AUC": roc_auc_score(
            y_binary, prob
        )
    })

metrics = pd.DataFrame(results)

metrics.to_csv(
    REPORTS / "final_model_comparison.csv",
    index=False
)

# 1. Accuracy comparison

fig, ax = plt.subplots(figsize=(9, 5))

bars = ax.bar(
    metrics["Model"],
    metrics["Accuracy"] * 100,
    color=colors,
    width=0.55
)

ax.bar_label(
    bars,
    fmt="%.2f%%",
    padding=5
)

ax.set_ylim(0, 108)
ax.set_ylabel("Accuracy (%)")
ax.set_title("Model Accuracy Comparison")
ax.grid(axis="y", alpha=0.18)

save(fig, "01_accuracy_comparison")

# 2. Performance metrics

fig, ax = plt.subplots(figsize=(11, 6))

columns = [
    "Accuracy",
    "Precision",
    "Recall",
    "Macro F1"
]

x = np.arange(len(models))
width = 0.18

for i, column in enumerate(columns):

    ax.bar(
        x + (i - 1.5) * width,
        metrics[column] * 100,
        width,
        label=column,
        color=colors[i]
    )

ax.set_xticks(x)
ax.set_xticklabels(metrics["Model"])
ax.set_ylim(0, 110)
ax.set_ylabel("Performance (%)")
ax.set_title("Comparative Classification Performance")
ax.legend(loc="lower right")
ax.grid(axis="y", alpha=0.15)

save(fig, "02_performance_metrics")

# 3. Confusion matrices

for key, name in models.items():

    cm = confusion_matrix(
        y,
        df[f"{key}_prediction"],
        labels=["fake", "real"]
    )

    fig, ax = plt.subplots(figsize=(6, 5))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Fake", "Real"]
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        colorbar=False,
        values_format="d"
    )

    ax.set_title(f"Confusion Matrix - {name}")

    save(fig, f"03_confusion_matrix_{key}")

# 4. ROC curves

fig, ax = plt.subplots(figsize=(8, 6))

for i, (key, name) in enumerate(models.items()):

    prob = df[f"{key}_probability_fake"]

    fpr, tpr, _ = roc_curve(y_binary, prob)
    auc = roc_auc_score(y_binary, prob)

    ax.plot(
        fpr, tpr,
        linewidth=2,
        color=colors[i],
        label=f"{name} (AUC={auc:.5f})"
    )

ax.plot(
    [0, 1], [0, 1],
    linestyle="--",
    color="gray"
)

ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve Comparison")
ax.legend(loc="lower right")
ax.grid(alpha=0.2)

save(fig, "04_roc_curves")

# 5. Precision-recall curves

fig, ax = plt.subplots(figsize=(8, 6))

for i, (key, name) in enumerate(models.items()):

    prob = df[f"{key}_probability_fake"]

    precision, recall, _ = precision_recall_curve(
        y_binary, prob
    )

    ap = average_precision_score(
        y_binary, prob
    )

    ax.plot(
        recall,
        precision,
        color=colors[i],
        linewidth=2,
        label=f"{name} (AP={ap:.5f})"
    )

ax.axhline(
    y_binary.mean(),
    linestyle="--",
    color="gray",
    label="Class prevalence"
)

ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("Precision-Recall Curve Comparison")
ax.legend(loc="lower left")
ax.grid(alpha=0.2)

save(fig, "05_precision_recall_curves")

# 6. Dataset distribution

splits = {}

for split in ["train", "validation", "test"]:

    data = pd.read_csv(
        f"data/splits/{split}.csv"
    )

    splits[split.capitalize()] = [
        int((data.label == "fake").sum()),
        int((data.label == "real").sum())
    ]

distribution = pd.DataFrame(
    splits,
    index=["Fake", "Real"]
).T

fig, ax = plt.subplots(figsize=(8, 5))

distribution.plot(
    kind="bar",
    color=["#ef4444", "#10b981"],
    ax=ax,
    rot=0
)

for container in ax.containers:
    ax.bar_label(container, padding=3)

ax.set_ylabel("Number of articles")
ax.set_title("Dataset Class Distribution")
ax.grid(axis="y", alpha=0.15)

save(fig, "06_dataset_distribution")

# 7. Publisher shortcut analysis

test = pd.read_csv("data/splits/test.csv")

marker = test.text.fillna("").str.contains(
    r"\breuters\b",
    case=False,
    regex=True
)

publisher = pd.DataFrame({
    "label": test.label,
    "marker": marker
})

rates = publisher.groupby("label")["marker"].mean() * 100

fig, ax = plt.subplots(figsize=(7, 5))

bars = ax.bar(
    ["Fake news", "Real news"],
    [rates["fake"], rates["real"]],
    color=["#ef4444", "#10b981"],
    width=0.5
)

ax.bar_label(bars, fmt="%.2f%%", padding=5)
ax.set_ylim(0, 110)
ax.set_ylabel("Articles containing Reuters (%)")
ax.set_title("Publisher Marker Association")
ax.grid(axis="y", alpha=0.15)

save(fig, "07_publisher_bias")

print("\nFINAL MODEL COMPARISON")
print(metrics.to_string(index=False))

print("\n" + "=" * 60)
print("ALL RESEARCH FIGURES GENERATED")
print("No model training performed.")
print("Figures directory:", OUT.resolve())
print("=" * 60)
