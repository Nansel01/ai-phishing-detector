import streamlit as st
import torch
import pandas as pd

from transformers import BertTokenizer, BertForSequenceClassification
from pathlib import Path
from lime.lime_text import LimeTextExplainer


# ==========================
# PAGE CONFIG
# ==========================

st.set_page_config(
    page_title="AI Phishing Detector",
    page_icon="🛡️",
    layout="centered"
)


# ==========================
# PATHS
# ==========================

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "final_model"


# ==========================
# LOAD MODEL
# ==========================

@st.cache_resource
def load_model():
    tokenizer = BertTokenizer.from_pretrained(MODEL_PATH)
    model = BertForSequenceClassification.from_pretrained(MODEL_PATH)
    model.eval()
    return tokenizer, model


tokenizer, model = load_model()

class_names = ["SAFE", "PHISHING"]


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

    return prediction, safe_probability, phishing_probability


# ==========================
# LIME FUNCTION
# ==========================

def predict_proba_for_lime(texts):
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


def explain_with_lime(text, prediction):
    explainer = LimeTextExplainer(
        class_names=class_names
    )

    explanation = explainer.explain_instance(
        text,
        predict_proba_for_lime,
        num_features=10,
        num_samples=500
    )

    explanation_list = explanation.as_list(
        label=prediction
    )

    df = pd.DataFrame(
        explanation_list,
        columns=[
            "word_or_phrase",
            "importance"
        ]
    )

    return df


# ==========================
# INTERFACE
# ==========================

st.title("AI Phishing Email Detector")

st.write(
    "This prototype uses a fine-tuned BERT model to classify emails as legitimate or phishing and explain the decision using LIME."
)

st.divider()

email_text = st.text_area(
    "Paste email text here:",
    height=250,
    placeholder="Example: Your account has been suspended. Click here to verify your password..."
)

analyze_button = st.button("Analyze Email")


if analyze_button:

    if not email_text.strip():
        st.warning("Please paste an email text first.")

    else:
        prediction, safe_prob, phishing_prob = predict_email(email_text)

        st.divider()

        if prediction == 1:
            st.error("Result: PHISHING EMAIL DETECTED")
        else:
            st.success("Result: SAFE EMAIL")

        st.subheader("Probability Scores")

        st.write(f"Safe probability: **{safe_prob:.4f}**")
        st.progress(safe_prob)

        st.write(f"Phishing probability: **{phishing_prob:.4f}**")
        st.progress(phishing_prob)

        st.divider()

        st.subheader("Model Interpretation")

        if prediction == 1:
            st.write(
                "The model detected patterns commonly associated with phishing, such as urgency, account verification, credential requests, or suspicious security warnings."
            )
        else:
            st.write(
                "The model classified this message as legitimate based on its language and structure."
            )

        st.divider()

        st.subheader("LIME Explanation")

        with st.spinner("Generating explanation..."):
            lime_df = explain_with_lime(
                email_text,
                prediction
            )

        st.write(
            "The table below shows words or phrases that influenced the model's decision."
        )

        st.dataframe(
            lime_df,
            use_container_width=True
        )

        st.bar_chart(
            lime_df.set_index("word_or_phrase")
        )


# ==========================
# SIDEBAR
# ==========================

st.sidebar.title("Project Info")

st.sidebar.write("Diploma topic:")
st.sidebar.write(
    "Development of an AI-based phishing attack detection model and its integration into corporate cybersecurity systems."
)

st.sidebar.write("Model:")
st.sidebar.write("BERT fine-tuned for binary email classification")

st.sidebar.write("XAI method:")
st.sidebar.write("LIME local text explanation")

st.sidebar.write("Classes:")
st.sidebar.write("0 = Safe Email")
st.sidebar.write("1 = Phishing Email")

st.sidebar.write("Main BERT metrics:")
st.sidebar.write("Accuracy: 0.9828")
st.sidebar.write("Precision: 0.9891")
st.sidebar.write("Recall: 0.9762")
st.sidebar.write("F1-score: 0.9826")

st.sidebar.write("External test:")
st.sidebar.write("Accuracy: 0.95")
st.sidebar.write("Recall: 1.0")