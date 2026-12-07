
import pandas as pd

fake = pd.read_csv("data/Fake.csv")
real = pd.read_csv("data/True.csv")

def normalize(series):
    return (
        series.fillna("")
        .astype(str)
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

fake["key"] = normalize(fake["title"]) + " " + normalize(fake["text"])
real["key"] = normalize(real["title"]) + " " + normalize(real["text"])

print("\n========== DATASET AUDIT ==========")

print("Original fake records:", len(fake))
print("Original real records:", len(real))

print("\nExact duplicate records:")
print("Fake:", fake.duplicated("key").sum())
print("Real:", real.duplicated("key").sum())

fake_keys = set(fake["key"])
real_keys = set(real["key"])

common = fake_keys.intersection(real_keys)

print("\nCross-label duplicate articles:", len(common))

print("\nMissing values:")
print("Fake:\n", fake[["title", "text"]].isna().sum())
print("Real:\n", real[["title", "text"]].isna().sum())

print("\nUnique normalized articles:")
print("Fake:", fake["key"].nunique())
print("Real:", real["key"].nunique())

print("\n========== AUDIT COMPLETE ==========")
