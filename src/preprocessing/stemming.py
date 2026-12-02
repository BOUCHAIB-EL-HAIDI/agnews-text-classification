
from nltk.stem import PorterStemmer


BATCH_SIZE = 1000

stemmer = PorterStemmer()


def stem_tokens(tokens):
    return [stemmer.stem(word) for word in tokens]


def process_dataset(dataset):

    def stem_batch(batch):
        return {
            "stemmed_tokens": [
                stem_tokens(tokens)
                for tokens in batch["tokens_without_stopwords"]
            ]
        }

    return dataset.map(
        stem_batch,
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
    from src.preprocessing.stop_words import process_dataset as remove_stopwords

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

    print("\nRemoving stop words...")
    filtered = remove_stopwords(tokenized)

    # Apply stemming
    print("\nApplying stemming...")
    stemmed = process_dataset(filtered)

    # Display results
    original_tokens = stemmed[0]["tokens_without_stopwords"]
    stemmed_tokens = stemmed[0]["stemmed_tokens"]

    print("\nStemming test successful!")
    print(f"Number of articles: {len(stemmed)}")

    print("\nOriginal tokens:")
    print(original_tokens)

    print("\nStemmed tokens:")
    print(stemmed_tokens)

    print("\nOriginal token count:", len(original_tokens))
    print("Stemmed token count:", len(stemmed_tokens))
