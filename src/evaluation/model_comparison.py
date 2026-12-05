
from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_PATH = PROJECT_ROOT / "results" / "model_comparison"
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)


models = {
    "SimpleRNN": PROJECT_ROOT / "reports/rnn/metrics.json",
    "LSTM": PROJECT_ROOT / "results/lstm/metrics.json",
    "GRU": PROJECT_ROOT / "results/gru/metrics.json"
}

rows = []

for name, path in models.items():
    with open(path, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    rows.append({
        "Model": name,
        "Accuracy": metrics["accuracy"],
        "Precision": metrics.get("precision_macro", metrics.get("precision")),
        "Recall": metrics.get("recall_macro", metrics.get("recall")),
        "Macro F1": metrics.get("f1_macro", metrics.get("f1_score")),
        "Weighted F1": metrics.get("f1_weighted")
    })


df = pd.DataFrame(rows)

print("\nMODEL COMPARISON")
print(df.to_string(index=False))

df.to_csv(OUTPUT_PATH / "comparison.csv", index=False)


df.set_index("Model")[["Accuracy", "Macro F1"]].plot(
    kind="bar",
    figsize=(8, 5),
    ylim=(0, 1),
    rot=0
)

plt.title("SimpleRNN vs LSTM vs GRU")
plt.ylabel("Score")
plt.tight_layout()
plt.savefig(OUTPUT_PATH / "performance_comparison.png")
plt.close()

print("\nComparison completed!")

