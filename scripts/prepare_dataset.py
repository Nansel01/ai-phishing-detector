import pandas as pd

print("Loading datasets...")

# ==========================
# LOAD DATA
# ==========================

enron = pd.read_csv(
    "data/raw/enron.csv"
)

phishing = pd.read_csv(
    "data/raw/phishing.csv"
)

print("\nEnron columns:")
print(enron.columns)

print("\nPhishing columns:")
print(phishing.columns)


# ==========================
# PROCESS ENRON
# legitimate emails
# ==========================

enron = enron[
    ["message"]
]

enron.columns = [
    "text"
]

enron["label"] = 0


# ==========================
# PROCESS PHISHING
# ==========================

phishing = phishing[
    [
        "Email Text",
        "Email Type"
    ]
]

phishing.columns = [
    "text",
    "type"
]

phishing["label"] = (
    phishing["type"]
    .map({
        "Safe Email": 0,
        "Phishing Email": 1
    })
)

print("\nPhishing labels:")
print(
    phishing["label"]
    .value_counts()
)

phishing = phishing[
    [
        "text",
        "label"
    ]
]


# ==========================
# MERGE
# ==========================

df = pd.concat(
    [
        enron,
        phishing
    ],
    ignore_index=True
)


# ==========================
# CLEAN
# ==========================

df = df.dropna()

df = df.drop_duplicates()

df = df[
    df["text"]
    .astype(str)
    .str.len()
    > 20
]


# ==========================
# SAVE
# ==========================

df.to_csv(
    "data/final_dataset.csv",
    index=False
)


# ==========================
# REPORT
# ==========================

print("\nDataset created.")

print("\nPreview:")
print(
    df.head()
)

print("\nShape:")
print(
    df.shape
)

print("\nFinal labels:")

print(
    df["label"]
    .value_counts()
)

print("\nSaved:")

print(
    "data/final_dataset.csv"
)