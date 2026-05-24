# AI Phishing Email Detector

## Project Topic

Development of an AI-based phishing attack detection model and its integration into a corporate cybersecurity system.

## Description

This project implements an intelligent phishing email detection system using a fine-tuned BERT model. The system classifies email text as either legitimate or phishing and provides probability scores for both classes.

The project also includes Explainable AI methods to improve the interpretability of model decisions for cybersecurity analysts and SOC environments.

## Main Components

- Dataset preparation and class balancing
- BERT-based phishing email classification
- Manual testing on unseen email examples
- External test set evaluation
- Streamlit web interface
- FastAPI REST API
- Docker containerization
- Explainable AI methods:
  - LIME
  - SHAP
  - Attention visualization

## Technologies Used

- Python
- PyTorch
- HuggingFace Transformers
- Scikit-learn
- Pandas
- NumPy
- Streamlit
- FastAPI
- Docker
- LIME
- SHAP
- Matplotlib

## Dataset

The project uses a phishing email dataset containing both legitimate and phishing email samples.

The dataset was cleaned, normalized, deduplicated, and balanced before training. The final balanced dataset contained:

- 6,524 legitimate emails
- 6,524 phishing emails
- 13,048 total emails

The original raw datasets are not included in this repository due to file size and licensing considerations.

## Model

The main model used in this project is BERT fine-tuned for binary email classification.

Classes:

- `0` = Safe Email
- `1` = Phishing Email

## Model Results

### BERT Test Set Results

- Accuracy: 0.9828
- Precision: 0.9891
- Recall: 0.9762
- F1-score: 0.9826

### External Test Results

An additional external test set was created using manually prepared unseen email examples.

- Accuracy: 0.95
- Precision: 0.9091
- Recall: 1.0
- F1-score: 0.9524

The external test showed that the model correctly detected all phishing emails in the test set, with one legitimate email incorrectly classified as phishing.

## Explainable AI

To improve transparency and interpretability, three XAI methods were implemented:

### LIME

LIME was used to generate local explanations for individual email classifications. It shows which words or phrases influenced the model's decision.

### SHAP

SHAP was used to estimate the contribution of individual tokens to the phishing probability.

### Attention Visualization

Attention weights from the BERT model were extracted to analyze which tokens received higher attention during classification.

## Streamlit Web Interface

The project includes a Streamlit web interface that allows users to:

- Paste email text
- Analyze the email
- View the classification result
- View safe/phishing probability scores
- View XAI-based explanation results

### Run Streamlit App

```bash
streamlit run app/app.py --server.fileWatcherType none
```

Then open:

```text
http://localhost:8501
```

## FastAPI REST API

The project also includes a FastAPI backend for integration with external systems such as SIEM platforms, SOC workflows, or corporate email gateways.

### Run FastAPI

```bash
uvicorn app.api:app --reload
```

Then open:

```text
http://127.0.0.1:8000/docs
```

### Example API Request

```json
{
  "text": "URGENT: Your account has been suspended. Verify your password immediately."
}
```

### Example API Response

```json
{
  "result": "PHISHING",
  "safe_probability": 0.0001,
  "phishing_probability": 0.9999
}
```

## Docker

The system was containerized using Docker to improve portability and simplify deployment.

### Build Docker Image

```bash
docker build -t phishing-ai-detector .
```

### Run Streamlit with Docker

```bash
docker run --rm -p 8501:8501 phishing-ai-detector
```

Then open:

```text
http://localhost:8501
```

### Run FastAPI with Docker

```bash
docker run --rm -p 8000:8000 phishing-ai-detector uvicorn app.api:app --host 0.0.0.0 --port 8000
```

Then open:

```text
http://localhost:8000/docs
```

## Project Structure

```text
phishing_ai_diploma/
│
├── app/
│   ├── app.py
│   ├── api.py
│   └── __init__.py
│
├── scripts/
│   ├── prepare_dataset.py
│   ├── prepare_dataset_v2.py
│   ├── balance_dataset.py
│   ├── train.py
│   ├── predict.py
│   ├── evaluate_external.py
│   ├── explain_lime.py
│   ├── explain_shap.py
│   └── explain_attention.py
│
├── results/
│   ├── external_test_results.csv
│   ├── lime_explanation.csv
│   ├── shap_explanation.csv
│   └── attention_explanation.csv
│
├── models/
│   └── final_model/
│
├── data/
│
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .gitignore
└── README.md
```

## Notes

Raw datasets, virtual environments, and large model weight files are not included in the repository due to file size limitations.

The trained model can be recreated by running the dataset preparation and training scripts.

Large files excluded from GitHub include:

- `venv/`
- `data/raw/`
- `data/final_dataset.csv`
- `data/final_balanced.csv`
- `models/final_model/model.safetensors`

## Academic Relevance

This project demonstrates the practical application of artificial intelligence methods for phishing email detection. The system combines transformer-based classification, explainability methods, a web interface, REST API integration, and Docker-based deployment.

The developed prototype can be considered a basis for integration into corporate cybersecurity systems, including SOC workflows, SIEM systems, and secure email gateway solutions.