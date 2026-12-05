
import sys
from pathlib import Path
import json
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from tensorflow.keras.models import load_model
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


DATA_PATH = PROJECT_ROOT / "data" / "processed" / "glove_sequences"
MODEL_PATH = PROJECT_ROOT / "models" / "lstm" / "best_lstm.keras"
OUTPUT_PATH = PROJECT_ROOT / "results" / "lstm"

CLASS_NAMES = ["World", "Sports", "Business", "Sci/Tech"]


def evaluate_lstm():
    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

    X_test = np.load(DATA_PATH / "X_test.npy")
    y_test = np.load(DATA_PATH / "y_test.npy")

    model = load_model(MODEL_PATH)

    loss, accuracy = model.evaluate(X_test, y_test, verbose=1)

    probabilities = model.predict(X_test, verbose=1)
    y_pred = np.argmax(probabilities, axis=1)

    metrics = {
        "loss": float(loss),
        "accuracy": float(accuracy),
        "precision_macro": float(
            precision_score(y_test, y_pred, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_test, y_pred, average="macro", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(y_test, y_pred, average="macro", zero_division=0)
        ),
        "f1_weighted": float(
            f1_score(y_test, y_pred, average="weighted", zero_division=0)
        )
    }

    report = classification_report(
        y_test,
        y_pred,
        labels=[0, 1, 2, 3],
        target_names=CLASS_NAMES,
        zero_division=0
    )

    matrix = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1, 2, 3]
    )

    print("\nLSTM Evaluation")
    print("=" * 50)

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    print("\nClassification Report:")
    print(report)

    print("Confusion Matrix:")
    print(matrix)

    with open(OUTPUT_PATH / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    with open(OUTPUT_PATH / "classification_report.txt", "w") as f:
        f.write(report)

    np.save(OUTPUT_PATH / "confusion_matrix.npy", matrix)
    np.save(OUTPUT_PATH / "predictions.npy", y_pred)

    print(f"\nResults saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    evaluate_lstm()
