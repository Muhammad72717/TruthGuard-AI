
import pandas as pd
import re

print("Loading original datasets...")

fake = pd.read_csv("data/Fake.csv")
real = pd.read_csv("data/True.csv")

def normalize(text):
    text = str(text).lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def clean_class(df, label):
    df = df[["title", "text"]].copy()

    df["title"] = df["title"].fillna("").astype(str)
    df["text"] = df["text"].fillna("").astype(str)

    df = df[df["text"].str.strip() != ""].copy()

    df["duplicate_key"] = (
        df["title"].apply(normalize)
        + " "
        + df["text"].apply(normalize)
    )

    df = df.drop_duplicates(
        subset=["duplicate_key"]
    ).copy()

    df["label"] = label
    return df

fake_clean = clean_class(fake, "fake")
real_clean = clean_class(real, "real")

print("\nUnique fake:", len(fake_clean))
print("Unique real:", len(real_clean))

# Verify no cross-label duplicate articles
overlap = set(fake_clean["duplicate_key"]) & set(
    real_clean["duplicate_key"]
)

print("Cross-label duplicates:", len(overlap))

if overlap:
    raise ValueError("Cross-label duplicates detected!")

# Combine independently cleaned classes
final_df = pd.concat(
    [fake_clean, real_clean],
    ignore_index=True
)

final_df = final_df[["title", "text", "label"]]

# Save final dataset
final_df.to_csv("data/news.csv", index=False)

print("\nDataset validation PASSED.")
print("Empty article bodies excluded.")
print("Cross-label duplicates: 0")
print("Saved: data/news.csv")

assert len(final_df) == 38653, "Unexpected dataset size!"

print("\nDataset validation PASSED.")
print("Saved: data/news.csv")
