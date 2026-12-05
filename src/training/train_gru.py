
import sys
from pathlib import Path
import json
import time
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from src.models.gru import build_gru_model
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint


DATA_PATH = PROJECT_ROOT / "data" / "processed" / "glove_sequences"
MODEL_PATH = PROJECT_ROOT / "models" / "gru"

BATCH_SIZE = 64
EPOCHS = 10


def train_gru():
    MODEL_PATH.mkdir(parents=True, exist_ok=True)

    X_train = np.load(DATA_PATH / "X_train.npy")
    y_train = np.load(DATA_PATH / "y_train.npy")

    X_validation = np.load(DATA_PATH / "X_validation.npy")
    y_validation = np.load(DATA_PATH / "y_validation.npy")

    embedding_matrix = np.load(DATA_PATH / "embedding_matrix.npy")

    with open(DATA_PATH / "sequence_config.json", "r") as f:
        config = json.load(f)

    model = build_gru_model(
        embedding_matrix=embedding_matrix,
        max_sequence_length=config["max_sequence_length"]
    )

    model.summary()

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=2,
            restore_best_weights=True
        ),
        ModelCheckpoint(
            filepath=str(MODEL_PATH / "best_gru.keras"),
            monitor="val_loss",
            save_best_only=True
        )
    ]

    start_time = time.perf_counter()

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_validation, y_validation),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks
    )

    training_time = time.perf_counter() - start_time

    print("\nGRU Training Metrics")
    print("=" * 50)

    for epoch in range(len(history.history["loss"])):
        print(f"\nEpoch {epoch + 1}")
        print(f"Training Loss:       {history.history['loss'][epoch]:.4f}")
        print(f"Training Accuracy:   {history.history['accuracy'][epoch]:.4f}")
        print(f"Validation Loss:     {history.history['val_loss'][epoch]:.4f}")
        print(f"Validation Accuracy: {history.history['val_accuracy'][epoch]:.4f}")

    history_data = {
        metric: [float(value) for value in values]
        for metric, values in history.history.items()
    }

    history_data["training_time_seconds"] = training_time

    with open(MODEL_PATH / "training_history.json", "w") as f:
        json.dump(history_data, f, indent=4)

    print(f"\nTraining time: {training_time:.2f} seconds")
    print("\nGRU training completed!")
    print(f"Best model saved to: {MODEL_PATH / 'best_gru.keras'}")
    print(f"Training history saved to: {MODEL_PATH / 'training_history.json'}")


if __name__ == "__main__":
    train_gru()
