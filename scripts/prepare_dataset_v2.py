import pandas as pd
import re

print("Loading phishing dataset...")

# ==========================
# LOAD DATA
# ==========================

df = pd.read_csv("data/raw/phishing.csv")

print("\nOriginal columns:")
print(df.columns)

print("\nOriginal label distribution:")
print(df["Email Type"].value_counts())


# ==========================
# SELECT AND RENAME COLUMNS
# ==========================

df = df[
    [
        "Email Text",
        "Email Type"
    ]
]

df.columns = [
    "text",
    "type"
]


# ==========================
# CREATE LABELS
# 0 = SAFE
# 1 = PHISHING
# ==========================

df["label"] = df["type"].map({
    "Safe Email": 0,
    "Phishing Email": 1
})


# ==========================
# CLEAN TEXT
# ==========================

def clean_text(text):
    text = str(text)

    # remove excessive spaces
    text = re.sub(r"\s+", " ", text)

    # remove leading/trailing spaces
    text = text.strip()

    return text


df["text"] = df["text"].apply(clean_text)


# ==========================
# REMOVE BAD ROWS
# ==========================

df = df.dropna()

df = df.drop_duplicates(subset=["text"])

df = df[
    df["text"].str.len() > 20
]


# ==========================
# BALANCE DATASET
# ==========================

safe = df[df["label"] == 0]
phishing = df[df["label"] == 1]

print("\nBefore balancing:")
print(df["label"].value_counts())

min_size = min(
    len(safe),
    len(phishing)
)

safe_balanced = safe.sample(
    n=min_size,
    random_state=42
)

phishing_balanced = phishing.sample(
    n=min_size,
    random_state=42
)

balanced = pd.concat(
    [
        safe_balanced,
        phishing_balanced
    ],
    ignore_index=True
)

balanced = balanced.sample(
    frac=1,
    random_state=42
)

balanced = balanced[
    [
        "text",
        "label"
    ]
]


# ==========================
# SAVE
# ==========================

balanced.to_csv(
    "data/final_balanced.csv",
    index=False
)

print("\nAfter balancing:")
print(balanced["label"].value_counts())

print("\nShape:")
print(balanced.shape)

print("\nSaved:")
print("data/final_balanced.csv")

print("\nPreview:")
print(balanced.head())