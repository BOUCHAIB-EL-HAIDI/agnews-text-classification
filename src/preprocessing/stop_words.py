
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


BATCH_SIZE = 1000

NEGATION_WORDS = {"no", "not", "nor", "never"}
STOP_WORDS = set(ENGLISH_STOP_WORDS) - NEGATION_WORDS


def remove_stop_words(tokens):
    return [word for word in tokens if word not in STOP_WORDS]


def process_dataset(dataset):

    def remove_batch(batch):
        return {
            "tokens_without_stopwords": [
                remove_stop_words(tokens)
                for tokens in batch["tokens"]
            ]
        }

    return dataset.map(
        remove_batch,
        batched=True,
        batch_size=BATCH_SIZE
    )


if __name__ == "__main__":

    import sys
    from pathlib import Path
    from datasets import load_from_disk

    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(PROJECT_ROOT))

    from src.preprocessing.normalization import normalize_dataset
    from src.preprocessing.word_tokenization import tokenize_dataset

    # Load training data
    print("Loading AG News dataset...")
    dataset = load_from_disk(
        str(PROJECT_ROOT / "data" / "processed" / "splits")
    )

    # Apply previous transformations
    print("\nNormalizing texts...")
    normalized = normalize_dataset(dataset["train"])

    print("\nApplying word tokenization...")
    tokenized = tokenize_dataset(normalized)

    # Remove stop words
    print("\nRemoving stop words...")
    processed = process_dataset(tokenized)

    # Display results
    original_tokens = processed[0]["tokens"]
    filtered_tokens = processed[0]["tokens_without_stopwords"]

    print("\nStop-word removal test successful!")
    print(f"Number of articles: {len(processed)}")

    print("\nOriginal tokens:")
    print(original_tokens)

    print("\nTokens without stop words:")
    print(filtered_tokens)

    print("\nOriginal token count:", len(original_tokens))
    print("Filtered token count:", len(filtered_tokens))
