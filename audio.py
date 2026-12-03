import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import classification_report, confusion_matrix

# Generate audio signals
np.random.seed(42)

sample_rate = 8000
duration = 1
time = np.linspace(0, duration, sample_rate)

def generate_audio(label):
    if label == 0:
        frequency = np.random.uniform(300, 600)
    else:
        frequency = np.random.uniform(1000, 1500)

    audio = np.sin(2 * np.pi * frequency * time)
    noise = np.random.normal(0, 0.1, sample_rate)

    return audio + noise

# Create training dataset
X_train = []
y_train = []

for i in range(500):
    label = i % 2
    X_train.append(generate_audio(label))
    y_train.append(label)

# Create testing dataset
X_test = []
y_test = []

for i in range(200):
    label = i % 2
    X_test.append(generate_audio(label))
    y_test.append(label)

X_train = np.array(X_train, dtype=np.float32)
X_test = np.array(X_test, dtype=np.float32)
y_train = np.array(y_train)
y_test = np.array(y_test)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

# Convert audio into spectrograms
def convert_to_spectrogram(audio):
    spec = tf.signal.stft(
        audio,
        frame_length=256,
        frame_step=128
    )

    spec = tf.abs(spec)
    spec = tf.expand_dims(spec, axis=-1)
    spec = tf.image.resize(spec, [64, 64])

    return spec

X_train_spec = convert_to_spectrogram(X_train)
X_test_spec = convert_to_spectrogram(X_test)

print("Spectrogram shape:", X_train_spec.shape)

# Build CNN model
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(64, 64, 1)),
    tf.keras.layers.Conv2D(32, 3, activation="relu"),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(64, 3, activation="relu"),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(2, activation="softmax")
])

# Compile model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Train model
history = model.fit(
    X_train_spec,
    y_train,
    epochs=2,
    batch_size=32,
    validation_split=0.2
)

# Evaluate model
loss, accuracy = model.evaluate(X_test_spec, y_test)

print("Test Loss:", loss)
print("Test Accuracy:", accuracy)

# Predict classes
predictions = model.predict(X_test_spec)
y_pred = np.argmax(predictions, axis=1)

# Classification report
print(classification_report(
    y_test,
    y_pred,
    target_names=["Low Frequency", "High Frequency"]
))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(5, 4))
plt.imshow(cm, cmap="Blues")
plt.xticks([0, 1], ["Low", "High"])
plt.yticks([0, 1], ["Low", "High"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Audio Classification Confusion Matrix")
plt.colorbar()

for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha="center", va="center")

plt.show()

# Display sample waveform
plt.figure(figsize=(10, 3))
plt.plot(time, X_train[0])
plt.title("Sample Audio Waveform")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.show()
