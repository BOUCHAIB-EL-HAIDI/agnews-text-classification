
import sys
from pathlib import Path
import json
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from src.representation.bow import load_processed_data

OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "glove_sequences"
VOCAB_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "representation"
    / "glove_model"
    / "vocabulary.json"
)

MAX_SEQUENCE_LENGTH = 300
PAD_TOKEN = "[PAD]"
UNK_TOKEN = "[UNK]"
PAD_ID = 0
UNK_ID = 1


def run_sequences_pipeline():

    dataset = load_processed_data()

    with open(VOCAB_PATH, "r", encoding="utf-8") as f:
        vocabulary = json.load(f)

    # Rebuild the same deterministic word-to-ID mapping
    words = sorted(vocabulary)

    word_to_id = {
        word: index + 2
        for index, word in enumerate(words)
    }

    vocab_size = len(word_to_id) + 2

    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

    for split_name, split_data in dataset.items():

        documents = split_data["lemmatized_tokens"]
        labels = np.asarray(split_data["label"], dtype=np.int32)

        if len(documents) != len(labels):
            raise ValueError(f"Data/label size mismatch in {split_name}")

        sequences = []

        for tokens in documents:

            sequence = [
                word_to_id.get(word, UNK_ID)
                for word in tokens
            ]

            sequence = sequence[:MAX_SEQUENCE_LENGTH]
            sequence += [PAD_ID] * (
                MAX_SEQUENCE_LENGTH - len(sequence)
            )

            sequences.append(sequence)

        X = np.asarray(sequences, dtype=np.int32)

        np.save(OUTPUT_PATH / f"X_{split_name}.npy", X)
        np.save(OUTPUT_PATH / f"y_{split_name}.npy", labels)

        print(f"{split_name}: X={X.shape}, y={labels.shape}")

    # Save word-to-ID mapping
    with open(
        OUTPUT_PATH / "word_vocabulary.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(word_to_id, f, ensure_ascii=False, indent=4)

    # Save special tokens
    special_tokens = {
        PAD_TOKEN: PAD_ID,
        UNK_TOKEN: UNK_ID
    }

    with open(
        OUTPUT_PATH / "special_tokens.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(special_tokens, f, indent=4)

    # Save configuration
    config = {
        "vocab_size": vocab_size,
        "pad_id": PAD_ID,
        "unk_id": UNK_ID,
        "max_sequence_length": MAX_SEQUENCE_LENGTH,
        "embedding_dimension": 100
    }

    with open(
        OUTPUT_PATH / "sequence_config.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(config, f, indent=4)

    print("\nGloVe sequences prepared successfully!")
    print(f"Vocabulary size: {vocab_size}")
    print(f"PAD ID: {PAD_ID} | UNK ID: {UNK_ID}")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    run_sequences_pipeline()
