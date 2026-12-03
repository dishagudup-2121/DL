!pip install -q datasets soundfile

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import soundfile as sf
import io

from datasets import load_dataset, Audio
from scipy.signal import resample_poly //Imports the resampling function.
It changes the sampling rate of audio.
from math import gcd

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# 1. Load dataset
dataset = load_dataset(
    "PolyAI/minds14",
    "en-US",
    split="train"
)

dataset = dataset.cast_column("audio", Audio(decode=False))

class_names = dataset.features["intent_class"].names

print("Dataset loaded!")
print("Total samples:", len(dataset))
print("Classes:", class_names)

# 2. Select maximum 20 samples per class
np.random.seed(42)

indices_by_class = {} 
//Creates an empty dictionary.A dictionary stores information in key-value pairs.

for i, label in enumerate(dataset["intent_class"]):
    indices_by_class.setdefault(label, []).append(i)

selected_indices = []

for label, indices in indices_by_class.items():
    chosen = np.random.choice(
        indices,
        size=min(20, len(indices)),
        replace=False//the same recording cannot be selected twice.
    )
    selected_indices.extend(chosen)

np.random.shuffle(selected_indices)
dataset = dataset.select(selected_indices)

print("Selected samples:", len(dataset))

# 3. Convert audio into spectrogram
def convert_to_spectrogram(audio_item):

    if audio_item["bytes"] is not None:
        audio, sr = sf.read(io.BytesIO(audio_item["bytes"]))
    else:
        audio, sr = sf.read(audio_item["path"])

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    if sr != 16000:
        g = gcd(sr, 16000)
        audio = resample_poly(audio, 16000 // g, sr // g)

    audio = audio.astype(np.float32)

    target_length = 16000 * 3

    if len(audio) < target_length:
        audio = np.pad(audio, (0, target_length - len(audio)))
    else:
        audio = audio[:target_length]

    spec = tf.signal.stft(
        audio,
        frame_length=512,
        frame_step=256
    )

    spec = tf.abs(spec)
    spec = tf.math.log(spec + 1e-6)
    spec = tf.expand_dims(spec, axis=-1)
    spec = tf.image.resize(spec, [64, 64])

    spec = (spec - tf.reduce_mean(spec)) / (
        tf.math.reduce_std(spec) + 1e-6
    )

    return spec.numpy()

# 4. Prepare data
X = []
y = []

for sample in dataset:
    X.append(convert_to_spectrogram(sample["audio"]))
    y.append(sample["intent_class"])

X = np.array(X, dtype=np.float32)
y = np.array(y)

print("Data shape:", X.shape)

# 5. Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training:", X_train.shape)
print("Testing:", X_test.shape)

# 6. Build CNN model
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(64, 64, 1)),
    tf.keras.layers.Conv2D(32, 3, activation="relu"),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(64, 3, activation="relu"),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(len(class_names), activation="softmax")
])

# 7. Compile model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# 8. Train model
history = model.fit(
    X_train,
    y_train,
    epochs=3,
    batch_size=16,
    validation_split=0.2
)

# 9. Evaluate model
loss, accuracy = model.evaluate(X_test, y_test)

print("Test Loss:", loss)
print("Test Accuracy:", accuracy)

# 10. Predict classes
predictions = model.predict(X_test)
y_pred = np.argmax(predictions, axis=1)

# 11. Classification report
print(classification_report(
    y_test,
    y_pred,
    labels=list(range(len(class_names))),
    target_names=class_names,
    zero_division=0
))

# 12. Confusion matrix
cm = confusion_matrix(
    y_test,
    y_pred,
    labels=list(range(len(class_names)))
)

plt.figure(figsize=(12, 9))
plt.imshow(cm, cmap="Blues")
plt.xticks(range(len(class_names)), class_names, rotation=90)
plt.yticks(range(len(class_names)), class_names)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("MINDS-14 Audio Classification")
plt.colorbar()
plt.tight_layout()
plt.show()

# 13. Accuracy and loss graphs
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="Training")
plt.plot(history.history["val_accuracy"], label="Validation")
plt.title("Model Accuracy")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="Training")
plt.plot(history.history["val_loss"], label="Validation")
plt.title("Model Loss")
plt.legend()

plt.tight_layout()
plt.show()
