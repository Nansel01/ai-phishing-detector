import torch
import numpy as np
import pandas as pd

from pathlib import Path

from lime.lime_text import LimeTextExplainer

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
# PREDICT PROBABILITIES
# Required by LIME
# ==========================

def predict_proba(texts):
    inputs = tokenizer(
        list(texts),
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
# LIME EXPLANATION
# ==========================

print("\nGenerating LIME explanation...")

explainer = LimeTextExplainer(
    class_names=class_names
)

explanation = explainer.explain_instance(
    email_text,
    predict_proba,
    num_features=12,
    num_samples=500
)

explanation_list = explanation.as_list(
    label=prediction
)


# ==========================
# SAVE RESULTS
# ==========================

df = pd.DataFrame(
    explanation_list,
    columns=[
        "word_or_phrase",
        "importance"
    ]
)

output_path = RESULTS_DIR / "lime_explanation.csv"

df.to_csv(
    output_path,
    index=False
)


# ==========================
# PRINT RESULTS
# ==========================

print("\nTop explanation features:")
print(df)

print("\nSaved explanation to:")
print(output_path)