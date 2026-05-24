import torch

from pathlib import Path

from fastapi import FastAPI

from pydantic import BaseModel

from transformers import BertTokenizer, BertForSequenceClassification


# ==========================
# APP CONFIG
# ==========================

app = FastAPI(
    title="AI Phishing Detection API",
    description="API for detecting phishing emails using a fine-tuned BERT model",
    version="1.0"
)


# ==========================
# MODEL PATH
# ==========================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "final_model"


# ==========================
# LOAD MODEL
# ==========================

tokenizer = BertTokenizer.from_pretrained(MODEL_PATH)

model = BertForSequenceClassification.from_pretrained(MODEL_PATH)

model.eval()


# ==========================
# REQUEST FORMAT
# ==========================

class EmailRequest(BaseModel):
    text: str


# ==========================
# PREDICTION FUNCTION
# ==========================

def predict_email(text: str):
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

    safe_probability = probabilities[0][0].item()

    phishing_probability = probabilities[0][1].item()

    prediction = torch.argmax(
        probabilities,
        dim=1
    ).item()

    if prediction == 1:
        result = "PHISHING"
    else:
        result = "SAFE"

    return {
        "result": result,
        "safe_probability": round(safe_probability, 4),
        "phishing_probability": round(phishing_probability, 4)
    }


# ==========================
# ROUTES
# ==========================

@app.get("/")
def home():
    return {
        "message": "AI Phishing Detection API is running"
    }


@app.post("/predict")
def predict(request: EmailRequest):
    result = predict_email(
        request.text
    )

    return result