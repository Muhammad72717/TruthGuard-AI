
import pandas as pd
import re

fake = pd.read_csv("data/Fake.csv")
real = pd.read_csv("data/True.csv")

def norm(x):
    return re.sub(r"\s+", " ", str(x).lower()).strip()

for name, df in [("FAKE", fake), ("REAL", real)]:
    keys = (
        df["title"].fillna("").apply(norm)
        + " "
        + df["text"].fillna("").apply(norm)
    )

    print(f"\n{name}")
    print("Original:", len(df))
    print("Unique normalized:", keys.nunique())
    print("Duplicates:", keys.duplicated().sum())

fake_keys = (
    fake["title"].fillna("").apply(norm)
    + " "
    + fake["text"].fillna("").apply(norm)
)

real_keys = (
    real["title"].fillna("").apply(norm)
    + " "
    + real["text"].fillna("").apply(norm)
)

print("\nCROSS-LABEL OVERLAP:", len(set(fake_keys) & set(real_keys)))

combined = pd.DataFrame({
    "key": list(fake_keys) + list(real_keys),
    "label": ["fake"] * len(fake_keys) + ["real"] * len(real_keys)
})

print("\nCombined unique:", combined["key"].nunique())
print("\nUnique records by class:")
print(combined.drop_duplicates("key")["label"].value_counts())
