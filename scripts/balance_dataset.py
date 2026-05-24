import pandas as pd

print("Loading dataset...")

df = pd.read_csv(
    "data/final_dataset.csv"
)

print("\nOriginal:")

print(
    df.label.value_counts()
)

# Split

legit = df[
    df.label == 0
]

phishing = df[
    df.label == 1
]

# Downsample legitimate

legit = legit.sample(
    n=len(phishing),
    random_state=42
)

balanced = pd.concat(
    [
        legit,
        phishing
    ]
)

# Shuffle

balanced = (
    balanced
    .sample(
        frac=1,
        random_state=42
    )
)

balanced.to_csv(
    "data/final_balanced.csv",
    index=False
)

print("\nBalanced:")

print(
    balanced.label.value_counts()
)

print("\nSaved:")
print(
    "data/final_balanced.csv"
)
