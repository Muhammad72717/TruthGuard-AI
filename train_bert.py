
import os
import json
import random
import argparse

import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from bert_model import BertFakeNewsClassifier


MODEL_NAME = "bert-base-uncased"

LABEL_MAP = {
    "fake": 0,
    "real": 1
}


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class NewsDataset(Dataset):

    def __init__(self, dataframe, tokenizer, max_length):

        self.texts = (
            dataframe["title"].fillna("").astype(str)
            + " "
            + dataframe["text"].fillna("").astype(str)
        ).tolist()

        self.labels = [
            LABEL_MAP[label]
            for label in dataframe["label"].tolist()
        ]

        print("Tokenizing", len(self.texts), "articles...")

        encoded = tokenizer(
            self.texts,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt"
        )

        self.input_ids = encoded["input_ids"]
        self.attention_masks = encoded["attention_mask"]

        print("Tokenization completed.")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):

        return {
            "input_ids": self.input_ids[index],
            "attention_mask": self.attention_masks[index],
            "labels": torch.tensor(
                self.labels[index],
                dtype=torch.long
            )
        }


def limit_dataset(df, limit, seed=42):

    if limit is None or limit >= len(df):
        return df.reset_index(drop=True)

    selected, _ = train_test_split(
        df,
        train_size=limit,
        random_state=seed,
        stratify=df["label"]
    )

    return selected.reset_index(drop=True)


def evaluate(model, loader, device):

    model.eval()

    actual = []
    predicted = []
    probabilities = []

    with torch.no_grad():

        for batch in loader:

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            labels = batch["labels"]

            logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            probs = torch.softmax(logits, dim=1)

            predictions = torch.argmax(probs, dim=1)

            actual.extend(labels.numpy().tolist())
            predicted.extend(predictions.cpu().numpy().tolist())
            probabilities.extend(probs[:, 1].cpu().numpy().tolist())

    accuracy = accuracy_score(actual, predicted)

    precision = precision_score(
        actual, predicted, pos_label=0, zero_division=0
    )

    recall = recall_score(
        actual, predicted, pos_label=0, zero_division=0
    )

    f1 = f1_score(
        actual, predicted, pos_label=0, zero_division=0
    )

    macro_f1 = f1_score(
        actual, predicted, average="macro", zero_division=0
    )

    auc = roc_auc_score(actual, probabilities)

    cm = confusion_matrix(actual, predicted, labels=[0, 1])

    return {
        "accuracy": float(accuracy),
        "precision_fake": float(precision),
        "recall_fake": float(recall),
        "f1_fake": float(f1),
        "macro_f1": float(macro_f1),
        "roc_auc_fake": float(auc),
        "confusion_matrix": cm.tolist(),
        "actual": actual,
        "predicted": predicted,
        "probability_real": probabilities
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--val-limit", type=int, default=None)

    args = parser.parse_args()

    seed_everything(42)

    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    device = torch.device("cpu")
    torch.set_num_threads(min(4, os.cpu_count() or 1))

    print("=" * 60)
    print("TRUTHGUARD AI - BERT CLASSIFICATION")
    print("=" * 60)

    print("\nDevice:", device)
    print("CPU threads:", torch.get_num_threads())
    print("Epochs:", args.epochs)
    print("Batch size:", args.batch_size)
    print("Maximum token length:", args.max_length)

    # Load datasets
    print("\nLoading datasets...")

    train_df = pd.read_csv("data/splits/train.csv")
    val_df = pd.read_csv("data/splits/validation.csv")

    train_df = limit_dataset(train_df, args.train_limit)
    val_df = limit_dataset(val_df, args.val_limit)

    print("Training articles:", len(train_df))
    print("Validation articles:", len(val_df))

    # Load tokenizer
    print("\nLoading pretrained BERT tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    train_dataset = NewsDataset(
        train_df, tokenizer, args.max_length
    )

    val_dataset = NewsDataset(
        val_df, tokenizer, args.max_length
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0
    )

    # Load model
    print("\nLoading pretrained BERT model...")

    model = BertFakeNewsClassifier(
        model_name=MODEL_NAME
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=0.01
    )

    total_steps = len(train_loader) * args.epochs

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * 0.1),
        num_training_steps=total_steps
    )

    criterion = torch.nn.CrossEntropyLoss()

    best_f1 = -1.0

    # Training loop
    for epoch in range(args.epochs):

        model.train()
        total_loss = 0.0

        print(f"\n========== EPOCH {epoch + 1}/{args.epochs} ==========")

        for step, batch in enumerate(train_loader):

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()

            logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            loss = criterion(logits, labels)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0
            )

            optimizer.step()
            scheduler.step()

            total_loss += loss.item()

            if (step + 1) % 25 == 0:
                print(
                    f"Batch {step + 1}/{len(train_loader)} "
                    f"| Loss: {loss.item():.4f}"
                )

        average_loss = total_loss / max(len(train_loader), 1)

        print("\nTraining loss:", round(average_loss, 4))

        print("\nEvaluating validation dataset...")

        results = evaluate(model, val_loader, device)

        print("Validation Accuracy:", round(results["accuracy"], 4))
        print("Validation Precision:", round(results["precision_fake"], 4))
        print("Validation Recall:", round(results["recall_fake"], 4))
        print("Validation F1:", round(results["f1_fake"], 4))
        print("Validation Macro F1:", round(results["macro_f1"], 4))
        print("Validation ROC-AUC:", round(results["roc_auc_fake"], 4))

        print("\nConfusion Matrix:")
        print(np.array(results["confusion_matrix"]))

        # Save best checkpoint
        if results["macro_f1"] > best_f1:

            best_f1 = results["macro_f1"]

            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "model_name": MODEL_NAME,
                    "max_length": args.max_length,
                    "num_classes": 2,
                    "label_map": LABEL_MAP
                },
                "models/bert_only_model.pt"
            )

            tokenizer.save_pretrained("models/bert_tokenizer")

            print("\nBest BERT model checkpoint saved.")

    # Save final results
    final_results = evaluate(model, val_loader, device)

    report = classification_report(
        final_results["actual"],
        final_results["predicted"],
        labels=[0, 1],
        target_names=["fake", "real"],
        output_dict=True,
        zero_division=0
    )

    metrics = {
        "model": "BERT-base-uncased",
        "experiment": "BERT-only",
        "dataset": "Validation",
        "training_records": len(train_df),
        "validation_records": len(val_df),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "training_loss": float(average_loss),
        "accuracy": final_results["accuracy"],
        "precision_fake": final_results["precision_fake"],
        "recall_fake": final_results["recall_fake"],
        "f1_fake": final_results["f1_fake"],
        "macro_f1": final_results["macro_f1"],
        "roc_auc_fake": final_results["roc_auc_fake"],
        "confusion_matrix": final_results["confusion_matrix"],
        "classification_report": report
    }

    with open("reports/bert_validation_metrics.json", "w") as file:
        json.dump(metrics, file, indent=4)

    pd.DataFrame({
        "actual_label": [
            "fake" if x == 0 else "real"
            for x in final_results["actual"]
        ],
        "predicted_label": [
            "fake" if x == 0 else "real"
            for x in final_results["predicted"]
        ],
        "probability_real": final_results["probability_real"]
    }).to_csv(
        "reports/bert_validation_predictions.csv",
        index=False
    )

    print("\n========== BERT EXPERIMENT COMPLETED ==========")
    print("Model: models/bert_only_model.pt")
    print("Tokenizer: models/bert_tokenizer/")
    print("Metrics: reports/bert_validation_metrics.json")
    print("Predictions: reports/bert_validation_predictions.csv")


if __name__ == "__main__":
    main()
