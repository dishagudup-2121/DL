# !pip install -q transformers scikit-learn matplotlib

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, Subset
from transformers import ViTForImageClassification
from sklearn.metrics import classification_report, confusion_matrix

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

# Dataset
train_data = torchvision.datasets.FashionMNIST(
    "./data", train=True, download=True, transform=transform
)
test_data = torchvision.datasets.FashionMNIST(
    "./data", train=False, download=True, transform=transform
)

train_data = Subset(train_data, range(500))
test_data = Subset(test_data, range(200))

train_loader = DataLoader(train_data, batch_size=8, shuffle=True)
test_loader = DataLoader(test_data, batch_size=8)

class_names = [
    "T-shirt", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]

# Load pretrained ViT
model = ViTForImageClassification.from_pretrained(
    "google/vit-base-patch16-224",
    num_labels=10,
    ignore_mismatched_sizes=True
)

# Freeze ViT layers
for p in model.vit.parameters():
    p.requires_grad = False

model = model.to(device)

# Training
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.classifier.parameters(), lr=0.001)

for epoch in range(2):
    model.train()
    model.vit.eval()
    total, correct, running_loss = 0, 0, 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(pixel_values=images)
        loss = criterion(outputs.logits, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        predicted = outputs.logits.argmax(dim=1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    print(
        f"Epoch {epoch+1}/2, "
        f"Loss={running_loss/len(train_loader):.4f}, "
        f"Accuracy={100*correct/total:.2f}%"
    )

# Testing
model.eval()
y_true, y_pred = [], []

with torch.no_grad():
    for images, labels in test_loader:
        outputs = model(pixel_values=images.to(device))
        predictions = outputs.logits.argmax(dim=1)

        y_true.extend(labels.numpy())
        y_pred.extend(predictions.cpu().numpy())

# Evaluation
print("\nClassification Report:")
print(classification_report(
    y_true, y_pred,
    target_names=class_names,
    zero_division=0
))

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(9, 7))
plt.imshow(cm, cmap="Blues")
plt.xticks(range(10), class_names, rotation=45)
plt.yticks(range(10), class_names)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("ViT Confusion Matrix")
plt.colorbar()
plt.tight_layout()
plt.show()
