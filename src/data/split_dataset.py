
from pathlib import Path
from datasets import load_from_disk, DatasetDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_PATH = PROJECT_ROOT / "data" / "raw" / "ag_news"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "splits"

# Load the original dataset
dataset = load_from_disk(str(RAW_PATH))

# Split training data into training and validation sets
split = dataset["train"].train_test_split(
    test_size=0.1,
    seed=42,
    stratify_by_column="label"
)

# Create the final dataset
final_dataset = DatasetDict({
    "train": split["train"],
    "validation": split["test"],
    "test": dataset["test"]
})

# Save the datasets
final_dataset.save_to_disk(str(OUTPUT_PATH))

# Display results
for name, data in final_dataset.items():
    print(f"{name}: {len(data)} articles")
    print(data.features["label"].names)
    print(data["label"].count(0),
          data["label"].count(1),
          data["label"].count(2),
          data["label"].count(3))
