import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load dataset
iris = load_iris()

X = iris.data
y = iris.target

print("Features:", X.shape)
print("Labels:", y.shape)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Normalize data
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Create MLP model
def create_model():
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(4,)),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(8, activation="relu"),
        tf.keras.layers.Dense(3, activation="softmax")
    ])

    return model

# Different learning rates
learning_rates = [0.001, 0.01, 0.1]

results = {}

# Train and evaluate models
for lr in learning_rates:

    print("\nLearning Rate:", lr)

    model = create_model()

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    history = model.fit(
        X_train,
        y_train,
        epochs=30,
        batch_size=8,
        validation_split=0.2,
        verbose=0
    )

    loss, accuracy = model.evaluate(
        X_test, y_test, verbose=0
    )

    results[lr] = {
        "history": history,
        "test_accuracy": accuracy,
        "test_loss": loss
    }

    print("Test Accuracy:", accuracy)
    print("Test Loss:", loss)

# Plot accuracy
plt.figure(figsize=(8, 5))

for lr in learning_rates:
    history = results[lr]["history"]

    plt.plot(
        history.history["accuracy"],
        label=f"Learning Rate {lr}"
    )

plt.title("Training Accuracy for Different Learning Rates")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.show()

# Plot loss
plt.figure(figsize=(8, 5))

for lr in learning_rates:
    history = results[lr]["history"]

    plt.plot(
        history.history["loss"],
        label=f"Learning Rate {lr}"
    )

plt.title("Training Loss for Different Learning Rates")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.show()

# Display comparison
print("\nLearning Rate Comparison")

for lr in learning_rates:
    print(
        "Learning Rate:", lr,
        "Accuracy:", results[lr]["test_accuracy"],
        "Loss:", results[lr]["test_loss"]
    )
