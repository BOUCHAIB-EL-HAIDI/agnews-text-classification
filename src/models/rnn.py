
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt

from tensorflow import keras
from tensorflow.keras import layers

from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    classification_report, confusion_matrix,
    ConfusionMatrixDisplay
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data/processed/glove_sequences"
MODEL_PATH = PROJECT_ROOT / "models/rnn"
REPORT_PATH = PROJECT_ROOT / "reports/rnn"

MODEL_PATH.mkdir(parents=True, exist_ok=True)
REPORT_PATH.mkdir(parents=True, exist_ok=True)
BEST_MODEL_PATH = MODEL_PATH / "best_rnn_agnews_glove.keras"

with open(DATA_PATH / "sequence_config.json", encoding="utf-8") as f:
    config = json.load(f)

VOCAB_SIZE = config["vocab_size"]
MAX_SEQUENCE_LENGTH = config["max_sequence_length"]

EMBEDDING_MATRIX = np.load(DATA_PATH / "embedding_matrix.npy")

with open(DATA_PATH / "word_vocabulary.json", encoding="utf-8") as f:
    word_to_id = json.load(f)

EMBEDDING_DIM = EMBEDDING_MATRIX.shape[1]
NUM_CLASSES = 4
BATCH_SIZE = 128
EPOCHS = 15
CLASS_NAMES = ["World", "Sports", "Business", "Sci-Tech"]

if len(word_to_id) + 2 != VOCAB_SIZE or EMBEDDING_MATRIX.shape[0] != VOCAB_SIZE:
    raise ValueError("Vocabulary and embedding matrix are incompatible.")

def load_split(name):
    X = np.load(DATA_PATH / f"X_{name}.npy")
    y = np.load(DATA_PATH / f"y_{name}.npy")
    return X, y

X_train, y_train = load_split("train")
X_val, y_val = load_split("validation")
X_test, y_test = load_split("test")

inputs = keras.Input(shape=(MAX_SEQUENCE_LENGTH,), dtype="int32")

x = layers.Embedding(
    input_dim=VOCAB_SIZE,
    output_dim=EMBEDDING_DIM,
    weights=[EMBEDDING_MATRIX],
    trainable=False,
    mask_zero=True
)(inputs)

# x = layers.SimpleRNN(64, activation="tanh")(x)
x = layers.SimpleRNN(
    64,
    activation="tanh",
    kernel_regularizer=keras.regularizers.l2(0.001),
    recurrent_regularizer=keras.regularizers.l2(0.001)
)(x)
x = layers.Dropout(0.5)(x)
outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

model = keras.Model(inputs, outputs)

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

callbacks = [
    keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True, verbose=1),
    keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=1, min_lr=1e-6, verbose=1),
    keras.callbacks.ModelCheckpoint(filepath=BEST_MODEL_PATH, monitor="val_loss", save_best_only=True, save_weights_only=False, mode="min", verbose=1)
]

history = model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=callbacks)
model = keras.models.load_model(BEST_MODEL_PATH)
model.save(MODEL_PATH / "rnn_agnews_glove.keras")

loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
y_pred = np.argmax(model.predict(X_test, batch_size=BATCH_SIZE), axis=1)

precision = precision_score(y_test, y_pred, average="macro", zero_division=0)
recall = recall_score(y_test, y_pred, average="macro", zero_division=0)
f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

print("\n===== RNN + GloVe RESULTS =====")
print(f"Loss:      {loss:.4f}")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")

report = classification_report(y_test, y_pred, target_names=CLASS_NAMES, zero_division=0)
print("\n", report)
(REPORT_PATH / "classification_report.txt").write_text(report, encoding="utf-8")

ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred), display_labels=CLASS_NAMES).plot(cmap="Blues", xticks_rotation=45)

plt.title("RNN + GloVe - Confusion Matrix")
plt.tight_layout()
plt.savefig(REPORT_PATH / "confusion_matrix.png", dpi=300)
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for metric, title in [("accuracy", "Accuracy"), ("loss", "Loss")]:
    axes[0 if metric == "accuracy" else 1].plot(history.history[metric], label="Training")
    axes[0 if metric == "accuracy" else 1].plot(history.history[f"val_{metric}"], label="Validation")
    axes[0 if metric == "accuracy" else 1].set_title(title)
    axes[0 if metric == "accuracy" else 1].set_xlabel("Epoch")
    axes[0 if metric == "accuracy" else 1].legend()

plt.tight_layout()
plt.savefig(REPORT_PATH / "training_history.png", dpi=300)
plt.close()

metrics = {
    "loss": float(loss),
    "accuracy": float(accuracy),
    "precision": float(precision),
    "recall": float(recall),
    "f1_score": float(f1)
}

with open(REPORT_PATH / "metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=4)

print("\nTraining and evaluation completed!")
