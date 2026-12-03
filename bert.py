# ============================================================
# CELL 1: INSTALL REQUIRED LIBRARIES
# ============================================================

# !pip install -q transformers datasets scikit-learn seaborn


# ============================================================
# CELL 2: IMPORT REQUIRED LIBRARIES
# ============================================================

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from torch.utils.data import DataLoader
from torch.optim import AdamW

from sklearn.metrics import accuracy_score, precision_score
from sklearn.metrics import recall_score, f1_score, confusion_matrix
from sklearn.metrics import classification_report


# ============================================================
# CELL 3: CHECK GPU AVAILABILITY
# ============================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", device)


# ============================================================
# CELL 4: LOAD IMDB DATASET
# ============================================================

dataset = load_dataset("imdb")

# Select samples for faster training
train_data = dataset["train"].shuffle(seed=42).select(range(2000))
test_data = dataset["test"].shuffle(seed=42).select(range(500))

print("Training Samples:", len(train_data))
print("Testing Samples:", len(test_data))


# ============================================================
# CELL 5: LOAD PRE-TRAINED BERT TOKENIZER
# ============================================================

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")


# ============================================================
# CELL 6: TOKENIZE THE TEXT DATA
# ============================================================

def tokenize_function(examples):

    return tokenizer(
        examples["text"],
        padding="max_length",
        truncation=True,
        max_length=128
    )


train_data = train_data.map(
    tokenize_function,
    batched=True
)

test_data = test_data.map(
    tokenize_function,
    batched=True
)


# Convert dataset into PyTorch tensors
train_data.set_format(
    type="torch",
    columns=["input_ids", "attention_mask", "label"]
)

test_data.set_format(
    type="torch",
    columns=["input_ids", "attention_mask", "label"]
)


# ============================================================
# CELL 7: CREATE DATALOADERS
# ============================================================

train_loader = DataLoader(
    train_data,
    batch_size=8,
    shuffle=True
)

test_loader = DataLoader(
    test_data,
    batch_size=8,
    shuffle=False
)


# ============================================================
# CELL 8: LOAD PRE-TRAINED BERT MODEL
# ============================================================

model = AutoModelForSequenceClassification.from_pretrained(
    "bert-base-uncased",
    num_labels=2
)

model = model.to(device)


# ============================================================
# CELL 9: DEFINE OPTIMIZER
# ============================================================

optimizer = AdamW(
    model.parameters(),
    lr=2e-5
)


# ============================================================
# CELL 10: TRAIN THE BERT MODEL
# ============================================================

epochs = 2

for epoch in range(epochs):

    model.train()
    total_loss = 0

    for batch in train_loader:

        input_ids = batch["input_ids"].to(device)

        attention_mask = batch["attention_mask"].to(device)

        labels = batch["label"].to(device)

        optimizer.zero_grad()

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )

        loss = outputs.loss

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    print(
        f"Epoch {epoch+1}, "
        f"Loss: {total_loss/len(train_loader):.4f}"
    )


# ============================================================
# CELL 11: EVALUATE THE MODEL
# ============================================================

model.eval()

y_true = []
y_pred = []

with torch.no_grad():

    for batch in test_loader:

        input_ids = batch["input_ids"].to(device)

        attention_mask = batch["attention_mask"].to(device)

        labels = batch["label"]

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        predictions = torch.argmax(
            outputs.logits,
            dim=1
        )

        y_true.extend(labels.numpy())

        y_pred.extend(predictions.cpu().numpy())


# ============================================================
# CELL 12: CALCULATE EVALUATION METRICS
# ============================================================

accuracy = accuracy_score(y_true, y_pred)

precision = precision_score(
    y_true, y_pred,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    y_true, y_pred,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    y_true, y_pred,
    average="weighted",
    zero_division=0
)

print("\nBERT Evaluation Results")

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)


# ============================================================
# CELL 13: DISPLAY CLASSIFICATION REPORT
# ============================================================

print("\nClassification Report:")

print(classification_report(
    y_true,
    y_pred,
    target_names=["Negative", "Positive"],
    zero_division=0
))


# ============================================================
# CELL 14: DISPLAY CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Negative", "Positive"],
    yticklabels=["Negative", "Positive"]
)

plt.xlabel("Predicted Sentiment")
plt.ylabel("Actual Sentiment")

plt.title("BERT Sentiment Classification Confusion Matrix")

plt.show()


# ============================================================
# CELL 15: TEST WITH SAMPLE REVIEWS
# ============================================================

sample_reviews = [
    "This movie was excellent and amazing.",
    "The movie was boring and disappointing."
]

inputs = tokenizer(
    sample_reviews,
    padding=True,
    truncation=True,
    max_length=128,
    return_tensors="pt"
)

inputs = {key: value.to(device) for key, value in inputs.items()}

model.eval()

with torch.no_grad():

    outputs = model(**inputs)

    predictions = torch.argmax(outputs.logits, dim=1)

for i in range(len(sample_reviews)):

    sentiment = "Positive" if predictions[i].item() == 1 else "Negative"

    print("Review:", sample_reviews[i])
    print("Predicted Sentiment:", sentiment)
    print("-------------------------")
