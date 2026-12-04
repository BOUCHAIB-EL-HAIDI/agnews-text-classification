
import sys
from pathlib import Path
import json
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from src.models.lstm import build_lstm_model
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint


DATA_PATH = PROJECT_ROOT / "data" / "processed" / "glove_sequences"
MODEL_PATH = PROJECT_ROOT / "models" / "lstm"

BATCH_SIZE = 64
EPOCHS = 10


def train_lstm():
    MODEL_PATH.mkdir(parents=True, exist_ok=True)

    X_train = np.load(DATA_PATH / "X_train.npy")
    y_train = np.load(DATA_PATH / "y_train.npy")

    X_validation = np.load(DATA_PATH / "X_validation.npy")
    y_validation = np.load(DATA_PATH / "y_validation.npy")

    embedding_matrix = np.load(DATA_PATH / "embedding_matrix.npy")

    with open(DATA_PATH / "sequence_config.json", "r") as f:
        config = json.load(f)

    model = build_lstm_model(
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
            filepath=str(MODEL_PATH / "best_lstm.keras"),
            monitor="val_loss",
            save_best_only=True
        )
    ]

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_validation, y_validation),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks
    )

    print("\nTraining Metrics")
    print("=" * 50)

    for epoch in range(len(history.history["loss"])):
        print(f"\nEpoch {epoch + 1}")
        print(f"Training Loss:      {history.history['loss'][epoch]:.4f}")
        print(f"Training Accuracy:  {history.history['accuracy'][epoch]:.4f}")
        print(f"Validation Loss:    {history.history['val_loss'][epoch]:.4f}")
        print(f"Validation Accuracy:{history.history['val_accuracy'][epoch]:.4f}")

    with open(MODEL_PATH / "training_history.json", "w") as f:
        json.dump(history.history, f, indent=4)

    print("\nLSTM training completed!")
    print(f"Best model saved to: {MODEL_PATH / 'best_lstm.keras'}")
    print(f"Training history saved to: {MODEL_PATH / 'training_history.json'}")


if __name__ == "__main__":
    train_lstm()
