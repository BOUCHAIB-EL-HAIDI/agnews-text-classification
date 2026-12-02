
from tokenizers import Tokenizer


BATCH_SIZE = 1000


def apply_bpe_tokenizer(dataset, tokenizer):

    def tokenize_batch(batch):
        encodings = tokenizer.encode_batch(batch["normalized_text"])

        return {
            "subword_tokens": [encoding.tokens for encoding in encodings],
            "input_ids": [encoding.ids for encoding in encodings]
        }

    return dataset.map(
        tokenize_batch,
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

    # Load dataset splits
    print("Loading dataset splits...")
    dataset = load_from_disk(
        str(PROJECT_ROOT / "data" / "processed" / "splits")
    )

    # Load trained BPE tokenizer
    print("\nLoading trained BPE tokenizer...")
    tokenizer = Tokenizer.from_file(
        str(PROJECT_ROOT / "models" / "tokenizers" / "bpe.json")
    )

    # Normalize and tokenize each split
    tokenized_dataset = {}

    for split_name, split_data in dataset.items():

        print(f"\nProcessing {split_name}...")

        normalized = normalize_dataset(split_data)

        tokenized = apply_bpe_tokenizer(normalized, tokenizer)

        tokenized_dataset[split_name] = tokenized

    # Display results
    train = tokenized_dataset["train"]

    print("\nBPE application completed successfully!")

    print("\nTraining articles:", len(train))
    print("Columns:", train.column_names)

    print("\nNormalized article:")
    print(train[0]["normalized_text"])

    print("\nSubword tokens:")
    print(train[0]["subword_tokens"])

    print("\nToken IDs:")
    print(train[0]["input_ids"])

    print("\nNumber of subword tokens:")
    print(len(train[0]["subword_tokens"]))

    print("\nVocabulary size:")
    print(tokenizer.get_vocab_size())
