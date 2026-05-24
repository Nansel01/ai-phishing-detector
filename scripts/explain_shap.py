import torch
import shap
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
# LOAD MODEL
# ==========================

print("Loading model...")

tokenizer = BertTokenizer.from_pretrained(
    MODEL_PATH
)

model = BertForSequenceClassification.from_pretrained(
    MODEL_PATH
)

model.eval()


# ==========================
# CLASS NAMES
# ==========================

class_names = [
    "SAFE",
    "PHISHING"
]


# ==========================
# PREDICTION FUNCTION FOR SHAP
# ==========================

def predict_proba(texts):
    if isinstance(texts, str):
        texts = [texts]

    texts = list(texts)

    inputs = tokenizer(
        texts,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=256
    )

    with torch.no_grad():
        outputs = model(**inputs)

    probabilities = torch.softmax(
        outputs.logits,
        dim=1
    )

    return probabilities.cpu().numpy()


# ==========================
# TEST EMAIL
# ==========================

email_text = """
URGENT: Your Microsoft 365 mailbox storage is full.
Please sign in immediately to avoid permanent account deactivation.
Failure to verify your account within 24 hours will result in loss of access.
"""


# ==========================
# MODEL PREDICTION
# ==========================

probs = predict_proba(
    [email_text]
)[0]

prediction = int(
    np.argmax(probs)
)

print("\nEmail:")
print(email_text.strip())

print("\nPrediction:")
print(class_names[prediction])

print("\nProbabilities:")
print("SAFE:", round(float(probs[0]), 4))
print("PHISHING:", round(float(probs[1]), 4))


# ==========================
# SHAP EXPLANATION
# ==========================

print("\nGenerating SHAP explanation...")

masker = shap.maskers.Text(
    tokenizer
)

explainer = shap.Explainer(
    predict_proba,
    masker,
    output_names=class_names
)

shap_values = explainer(
    [email_text]
)


# ==========================
# EXTRACT TOKEN IMPORTANCE
# ==========================

tokens = list(
    shap_values.data[0]
)

values = shap_values.values

# For binary classification, SHAP usually returns:
# shape = [samples, tokens, classes]
if len(values.shape) == 3:
    phishing_values = values[0, :, 1]
else:
    phishing_values = values[0]

min_len = min(
    len(tokens),
    len(phishing_values)
)

tokens = tokens[:min_len]

phishing_values = phishing_values[:min_len]

df = pd.DataFrame(
    {
        "token": tokens,
        "shap_value_for_phishing": phishing_values
    }
)

df["absolute_importance"] = (
    df["shap_value_for_phishing"]
    .abs()
)

df = df.sort_values(
    by="absolute_importance",
    ascending=False
)


# ==========================
# SAVE RESULTS
# ==========================

output_csv = RESULTS_DIR / "shap_explanation.csv"

df.to_csv(
    output_csv,
    index=False
)

print("\nTop SHAP features:")
print(
    df.head(15)
)

print("\nSaved SHAP explanation to:")
print(output_csv)