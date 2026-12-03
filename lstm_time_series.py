import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.preprocessing import MinMaxScaler

# Generate time-series dataset
np.random.seed(42)
time = np.arange(500)

data = np.sin(0.05 * time)
data = data + np.random.normal(0, 0.05, 500)

# Visualize dataset
plt.figure(figsize=(10, 4))
plt.plot(data)
plt.title("Time Series Dataset")
plt.xlabel("Time")
plt.ylabel("Value")
plt.show()

# Normalize data
scaler = MinMaxScaler(feature_range=(0, 1))
data = scaler.fit_transform(data.reshape(-1, 1))

# Create sequences
X = []
y = []

for i in range(len(data) - 10):
    X.append(data[i:i+10])
    y.append(data[i+10])

X = np.array(X)
y = np.array(y)

print("X shape:", X.shape)
print("y shape:", y.shape)

# Split dataset chronologically
split = int(len(X) * 0.8)

X_train = X[:split]
X_test = X[split:]

y_train = y[:split]
y_test = y[split:]

# Build LSTM model
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(10, 1)),
    tf.keras.layers.LSTM(50),
    tf.keras.layers.Dense(1)
])

# Compile model
model.compile(
    optimizer="adam",
    loss="mean_squared_error"
)

# Train model
history = model.fit(
    X_train,
    y_train,
    epochs=20,
    batch_size=16,
    validation_split=0.2,
    verbose=1
)

# Predict
predictions = model.predict(X_test)

# Convert to original scale
predictions = scaler.inverse_transform(predictions)
actual = scaler.inverse_transform(y_test)

# Plot actual vs predicted
plt.figure(figsize=(10, 5))
plt.plot(actual, label="Actual Values")
plt.plot(predictions, label="Predicted Values")
plt.title("LSTM Time Series Prediction")
plt.xlabel("Time")
plt.ylabel("Value")
plt.legend()
plt.show()

# Plot loss
plt.figure(figsize=(8, 4))
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("LSTM Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.show()
