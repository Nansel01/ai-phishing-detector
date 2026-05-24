import pandas as pd
import torch

from transformers import BertTokenizer, BertForSequenceClassification

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# ==========================
# LOAD MODEL
# ==========================

MODEL_PATH = "models/final_model"

tokenizer = BertTokenizer.from_pretrained(MODEL_PATH)

model = BertForSequenceClassification.from_pretrained(MODEL_PATH)

model.eval()


# ==========================
# LOAD EXTERNAL TEST DATA
# ==========================

df = pd.read_csv("data/external_test.csv")

texts = df["text"].astype(str).tolist()

true_labels = df["label"].tolist()


# ==========================
# PREDICTION FUNCTION
# ==========================

def predict(text):
    inputs = tokenizer(
        text,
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

    prediction = torch.argmax(
        probabilities,
        dim=1
    ).item()

    safe_probability = probabilities[0][0].item()
    phishing_probability = probabilities[0][1].item()

    return prediction, safe_probability, phishing_probability


# ==========================
# RUN EVALUATION
# ==========================

predictions = []
safe_probs = []
phishing_probs = []

for text in texts:
    pred, safe_p, phishing_p = predict(text)

    predictions.append(pred)
    safe_probs.append(safe_p)
    phishing_probs.append(phishing_p)


# ==========================
# METRICS
# ==========================

accuracy = accuracy_score(true_labels, predictions)

precision = precision_score(true_labels, predictions)

recall = recall_score(true_labels, predictions)

f1 = f1_score(true_labels, predictions)

cm = confusion_matrix(true_labels, predictions)


print("\nExternal Test Results")
print("=====================")

print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1-score:", round(f1, 4))

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(
    classification_report(
        true_labels,
        predictions,
        target_names=[
            "Safe",
            "Phishing"
        ]
    )
)


# ==========================
# SAVE DETAILED RESULTS
# ==========================

df["prediction"] = predictions

df["safe_probability"] = safe_probs

df["phishing_probability"] = phishing_probs

df["correct"] = df["label"] == df["prediction"]

df.to_csv(
    "results/external_test_results.csv",
    index=False
)

print("\nSaved detailed results to:")
print("results/external_test_results.csv")