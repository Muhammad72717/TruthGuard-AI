
import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path

print("Loading final dataset...")

df = pd.read_csv("data/news.csv")

# Basic validation
assert {"title", "text", "label"}.issubset(df.columns)
assert df["label"].isin(["fake", "real"]).all()
assert df["text"].notna().all()

print("Total records:", len(df))
print("\nOriginal distribution:")
print(df["label"].value_counts())

# First split: 70% training, 30% temporary
train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    random_state=42,
    stratify=df["label"]
)

# Second split: 15% validation, 15% testing
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=42,
    stratify=temp_df["label"]
)

# Save datasets
Path("data/splits").mkdir(parents=True, exist_ok=True)

train_df.to_csv("data/splits/train.csv", index=False)
val_df.to_csv("data/splits/validation.csv", index=False)
test_df.to_csv("data/splits/test.csv", index=False)

print("\n========== DATA SPLIT RESULTS ==========")

for name, subset in [
    ("TRAINING", train_df),
    ("VALIDATION", val_df),
    ("TESTING", test_df)
]:
    print(f"\n{name}")
    print("Records:", len(subset))
    print(subset["label"].value_counts())

# Verify no overlap between splits
train_ids = set(train_df.index)
val_ids = set(val_df.index)
test_ids = set(test_df.index)

assert not train_ids.intersection(val_ids)
assert not train_ids.intersection(test_ids)
assert not val_ids.intersection(test_ids)

assert len(train_df) + len(val_df) + len(test_df) == len(df)

print("\nAll split checks passed.")
print("Training, validation and testing files saved.")
