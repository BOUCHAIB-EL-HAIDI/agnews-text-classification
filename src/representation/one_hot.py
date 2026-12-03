
from datasets import load_from_disk
from sklearn.preprocessing import OneHotEncoder
from scipy.sparse import vstack, save_npz
from pathlib import Path
import numpy as np
import json


def build_vocabulary(tokens):
    return sorted(set(word for article in tokens for word in article))


def encode_split(articles, encoder, batch_size=1000):
    matrices = []
    offsets = [0]

    for start in range(0, len(articles), batch_size):
        batch = articles[start:start + batch_size]

        tokens = [word for article in batch for word in article]

        if tokens:
            matrices.append(
                encoder.transform(np.array(tokens).reshape(-1, 1))
            )

        for article in batch:
            offsets.append(offsets[-1] + len(article))

    return vstack(matrices, format="csr"), np.array(offsets)


def main():
    dataset = load_from_disk("data/processed/final")

    output_dir = Path("data/processed/representation/one_hot")

    output_dir.mkdir(parents=True, exist_ok=True)

    vocabulary = build_vocabulary(
        dataset["train"]["lemmatized_tokens"]
    )

    encoder = OneHotEncoder(
        categories=[vocabulary],
        handle_unknown="ignore"
    )
    encoder.fit(np.array(vocabulary).reshape(-1, 1))

    with open(output_dir / "vocabulary.json", "w") as f:
        json.dump(vocabulary, f)

    for split in ["train", "validation", "test"]:
        matrix, offsets = encode_split(
            dataset[split]["lemmatized_tokens"], encoder
        )

        save_npz(output_dir / f"{split}.npz", matrix)
        np.save(output_dir / f"{split}_offsets.npy", offsets)

        print(f"{split}: {matrix.shape}")

    print("Vocabulary size:", len(vocabulary))


if __name__ == "__main__":
    main()
