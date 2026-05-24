import torch
from transformers import BertTokenizer, BertForSequenceClassification


# ==========================
# LOAD TRAINED MODEL
# ==========================

MODEL_PATH = "models/final_model"

tokenizer = BertTokenizer.from_pretrained(MODEL_PATH)
model = BertForSequenceClassification.from_pretrained(MODEL_PATH)

model.eval()


# ==========================
# PREDICTION FUNCTION
# ==========================

def predict_email(text):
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

    return result, safe_probability, phishing_probability


# ==========================
# TEST EMAILS
# ==========================

test_emails = [
    """
    Hello Michael,

    Please find attached the updated meeting agenda for tomorrow.
    Let me know if you want to add anything before the call.

    Best regards,
    Anna
    """,

    """
    URGENT: Your bank account has been temporarily suspended.
    Click the link below immediately to verify your login details
    and restore access to your account.
    """,

    """
    Dear employee,

    Your Microsoft 365 mailbox storage is full.
    Please sign in now to avoid permanent account deactivation.
    Failure to verify within 24 hours will result in loss of access.
    """,

    """
    Hi team,

    The project deadline has been moved to Friday.
    Please update your reports before the end of the week.
    """,

    """
    Congratulations! You have won a $500 gift card.
    To claim your prize, enter your email password and banking details now.
    """,

    """
    Dear customer,

    We detected unusual activity on your PayPal account.
    Please confirm your identity immediately to prevent account closure.
    """
]


# ==========================
# RUN TESTS
# ==========================

for i, email in enumerate(test_emails, start=1):
    result, safe_prob, phishing_prob = predict_email(email)

    print("\n" + "=" * 60)
    print(f"TEST EMAIL {i}")
    print("=" * 60)

    print(email.strip())

    print("\nPrediction:", result)
    print("Safe probability:", round(safe_prob, 4))
    print("Phishing probability:", round(phishing_prob, 4))