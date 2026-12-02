
import re
import unicodedata
from pathlib import Path
from datasets import load_from_disk


def normalize_text(text):
    # Unicode normalization
    text = unicodedata.normalize("NFKC", text)

    # Convert to lowercase
    text = text.lower()

    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    # Remove punctuation
    text = re.sub(r"[^\w\s]", " ", text)

    # Replace underscores with spaces
    text = text.replace("_", " ")

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


def normalize_dataset(dataset):

    def normalize_batch(batch):
        return {
            "normalized_text": [
                normalize_text(text) for text in batch["text"]
            ]
        }

    return dataset.map(normalize_batch, batched=True)


if __name__ == "__main__":

    PROJECT_ROOT = Path(__file__).resolve().parents[2]

    # Load the split dataset
    dataset = load_from_disk(
        str(PROJECT_ROOT / "data" / "processed" / "splits")
    )

    # Test normalization on training data
    normalized = normalize_dataset(dataset["train"])

    # Display results
    print("\nNormalization test successful!")
    print(f"Number of articles: {len(normalized)}")
    print(f"Columns: {normalized.column_names}")

    print("\nOriginal text:")
    print(normalized[0]["text"])

    print("\nNormalized text:")
    print(normalized[0]["normalized_text"])
