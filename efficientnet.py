# IMPORT LIBRARIES
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision

from torchvision import models, transforms
from torch.utils.data import DataLoader, Subset

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import classification_report, confusion_matrix

# SELECT DEVICE
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# PREPROCESSING
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# LOAD DATASET
train_data = torchvision.datasets.FashionMNIST(
    root='./data', train=True, download=True, transform=transform
)

test_data = torchvision.datasets.FashionMNIST(
    root='./data', train=False, download=True, transform=transform
)

# SELECT SMALL DATASET
train_data = Subset(train_data, range(2000))
test_data = Subset(test_data, range(500))

# CREATE DATA LOADERS
train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
test_loader = DataLoader(test_data, batch_size=32, shuffle=False)

# LOAD PRETRAINED EFFICIENTNETB0
model = models.efficientnet_b0(
    weights=models.EfficientNet_B0_Weights.DEFAULT
)

# FREEZE FEATURE EXTRACTION LAYERS
for param in model.features.parameters():
    param.requires_grad = False

# REPLACE FINAL CLASSIFICATION LAYER
model.classifier[1] = nn.Linear(
    model.classifier[1].in_features, 10
)

model = model.to(device)

# COMPILE MODEL
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.classifier.parameters(), lr=0.001)

# TRAIN MODEL
epochs = 2

for epoch in range(epochs):

    model.train()
    model.features.eval()

    running_loss = 0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total

    print("Epoch:", epoch + 1)
    print("Loss:", running_loss / len(train_loader))
    print("Accuracy:", accuracy)

# TEST MODEL
model.eval()

y_true = []
y_pred = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)
        _, predicted = torch.max(outputs, 1)

        y_true.extend(labels.numpy())
        y_pred.extend(predicted.cpu().numpy())

# CLASS NAMES
class_names = [
    'T-shirt', 'Trouser', 'Pullover', 'Dress', 'Coat',
    'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot'
]

# CLASSIFICATION REPORT
print("\nEfficientNetB0 Classification Report:")

print(classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    zero_division=0
))

# CONFUSION MATRIX
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(9, 7))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=class_names,
    yticklabels=class_names
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("EfficientNetB0 Confusion Matrix")
plt.show()
