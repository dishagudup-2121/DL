import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load dataset
wine = load_wine()

X = wine.data
y = wine.target

print("Dataset shape:", X.shape)
print("Target shape:", y.shape)

# Convert into DataFrame
df = pd.DataFrame(X, columns=wine.feature_names)
df["target"] = y

print("\nFirst five rows:")
print(df.head())

# Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining data:", X_train.shape)
print("Testing data:", X_test.shape)

# Normalize data
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("\nNormalized data:")
print(X_train[:5])

# Visualize class distribution
plt.figure(figsize=(8, 5))
plt.hist(y, bins=3, edgecolor="black")
plt.title("Wine Dataset Class Distribution")
plt.xlabel("Wine Class")
plt.ylabel("Number of Samples")
plt.show()

# Visualize alcohol feature
plt.figure(figsize=(8, 5))
plt.hist(X[:, 0], bins=20, edgecolor="black")
plt.title("Distribution of Alcohol Feature")
plt.xlabel("Alcohol")
plt.ylabel("Frequency")
plt.show()
