import pandas as pd
import numpy as np

from datasets import Dataset

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support
)

from transformers import (
    BertTokenizer,
    BertForSequenceClassification,
    TrainingArguments,
    Trainer
)


print("Loading dataset...")

df = pd.read_csv(
    "data/final_balanced.csv"
)

df["text"] = (
    df["text"]
    .astype(str)
)

train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)


print("\nTrain size:")
print(len(train_df))

print("\nTest size:")
print(len(test_df))


tokenizer = (
    BertTokenizer
    .from_pretrained(
        "bert-base-uncased"
    )
)


def tokenize(batch):

    return tokenizer(
        batch["text"],
        truncation=True,
        padding="max_length",
        max_length=256
    )


train_ds = (
    Dataset
    .from_pandas(train_df)
)

test_ds = (
    Dataset
    .from_pandas(test_df)
)

train_ds = train_ds.map(
    tokenize,
    batched=True
)

test_ds = test_ds.map(
    tokenize,
    batched=True
)


train_ds = train_ds.remove_columns(
    ["text"]
)

test_ds = test_ds.remove_columns(
    ["text"]
)


train_ds.set_format(
    "torch"
)

test_ds.set_format(
    "torch"
)


model = (
    BertForSequenceClassification
    .from_pretrained(
        "bert-base-uncased",
        num_labels=2
    )
)


def metrics(eval_pred):

    logits, labels = eval_pred

    preds = np.argmax(
        logits,
        axis=-1
    )

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            labels,
            preds,
            average="binary"
        )
    )

    acc = accuracy_score(
        labels,
        preds
    )

    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


args = TrainingArguments(

    output_dir="./models",

    num_train_epochs=2,

    per_device_train_batch_size=8,

    per_device_eval_batch_size=8,

    eval_strategy="epoch",

    save_strategy="epoch"
)


trainer = Trainer(

    model=model,

    args=args,

    train_dataset=train_ds,

    eval_dataset=test_ds,

    compute_metrics=metrics
)


print("\nTraining...")

trainer.train()


trainer.save_model(
    "./models/final_model"
)

tokenizer.save_pretrained(
    "./models/final_model"
)

print("\nDONE")