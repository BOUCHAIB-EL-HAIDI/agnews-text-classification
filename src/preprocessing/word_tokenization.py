
from pathlib import Path
from datasets import load_from_disk


BATCH_SIZE = 1000


def tokenize_text(text):
    return text.split()


def tokenize_dataset(dataset):

    def tokenize_batch(batch):
        return {
            "tokens": [
                tokenize_text(text)
                for text in batch["normalized_text"]
            ]
        }

    return dataset.map(
        tokenize_batch,
        batched=True,
        batch_size=BATCH_SIZE
    )


if __name__ == "__main__":

    PROJECT_ROOT = Path(__file__).resolve().parents[2]

    # Import normalization for testing
    import sys
    sys.path.insert(0, str(PROJECT_ROOT))

    from src.preprocessing.normalization import normalize_dataset

    # Load the split dataset
    print("Loading AG News dataset...")
    dataset = load_from_disk(
        str(PROJECT_ROOT / "data" / "processed" / "splits")
    )

    # Normalize training data first
    print("\nNormalizing training data...")
    normalized_dataset = normalize_dataset(dataset["train"])

    # Apply word-level tokenization
    print("\nApplying word-level tokenization...")
    tokenized_dataset = tokenize_dataset(normalized_dataset)

    # Display results
    print("\nWord tokenization test successful!")
    print(f"Number of articles: {len(tokenized_dataset)}")
    print(f"Columns: {tokenized_dataset.column_names}")

    print("\nNormalized article:")
    print(tokenized_dataset[0]["normalized_text"])

    print("\nWord tokens:")
    print(tokenized_dataset[0]["tokens"])

    print("\nNumber of tokens:")
    print(len(tokenized_dataset[0]["tokens"]))
