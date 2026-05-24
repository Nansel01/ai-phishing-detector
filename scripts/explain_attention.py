import torch
import pandas as pd
import numpy as np

from pathlib import Path
from transformers import BertTokenizer, BertForSequenceClassification


# ==========================
# PATHS
# ==========================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "final_model"

RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(
    exist_ok=True
)


# ==========================
# LOAD MODEL WITH ATTENTION OUTPUT
# ==========================

print("Loading model...")

tokenizer = BertTokenizer.from_pretrained(
    MODEL_PATH
)

model = BertForSequenceClassification.from_pretrained(
    MODEL_PATH,
    output_attentions=True,
    attn_implementation="eager"
)

model.eval()


# ==========================
# TEST EMAIL
# ==========================

email_text = """
URGENT: Your Microsoft 365 mailbox storage is full.
Please sign in immediately to avoid permanent account deactivation.
Failure to verify your account within 24 hours will result in loss of access.
"""


# ==========================
# TOKENIZE
# ==========================

inputs = tokenizer(
    email_text,
    return_tensors="pt",
    truncation=True,
    padding=True,
    max_length=256
)


# ==========================
# MODEL OUTPUT
# ==========================

with torch.no_grad():
    outputs = model(
        **inputs,
        output_attentions=True
    )


# ==========================
# PREDICTION
# ==========================

probabilities = torch.softmax(
    outputs.logits,
    dim=1
)

prediction = torch.argmax(
    probabilities,
    dim=1
).item()

if prediction == 1:
    result = "PHISHING"
else:
    result = "SAFE"


print("\nEmail:")
print(email_text.strip())

print("\nPrediction:")
print(result)

print("\nProbabilities:")
print("SAFE:", round(probabilities[0][0].item(), 4))
print("PHISHING:", round(probabilities[0][1].item(), 4))


# ==========================
# EXTRACT ATTENTION
# ==========================

# outputs.attentions is a tuple:
# one tensor per BERT layer
# shape: [batch, heads, tokens, tokens]

attentions = outputs.attentions

# Use final BERT layer
last_layer_attention = attentions[-1]

# Remove batch dimension
# shape becomes: [heads, tokens, tokens]
last_layer_attention = last_layer_attention[0]

# Average across attention heads
# shape becomes: [tokens, tokens]
average_attention = last_layer_attention.mean(
    dim=0
)

# Use attention from [CLS] token to all other tokens
cls_attention = average_attention[0]

# Get input tokens
input_ids = inputs["input_ids"][0]

tokens = tokenizer.convert_ids_to_tokens(
    input_ids
)

attention_scores = cls_attention.cpu().numpy()


# ==========================
# CREATE DATAFRAME
# ==========================

df = pd.DataFrame(
    {
        "token": tokens,
        "attention_score": attention_scores
    }
)

# Remove special tokens and padding
df = df[
    ~df["token"].isin(
        [
            "[CLS]",
            "[SEP]",
            "[PAD]"
        ]
    )
]

# Remove empty tokens
df = df[
    df["token"].astype(str).str.strip() != ""
]

# Sort by attention
df = df.sort_values(
    by="attention_score",
    ascending=False
)

# Add normalized score
df["normalized_attention"] = (
    df["attention_score"] / df["attention_score"].sum()
)


# ==========================
# SAVE RESULTS
# ==========================

output_path = RESULTS_DIR / "attention_explanation.csv"

df.to_csv(
    output_path,
    index=False
)


# ==========================
# PRINT RESULTS
# ==========================

print("\nTop attention tokens:")
print(
    df.head(15)
)

print("\nSaved attention explanation to:")
print(output_path)