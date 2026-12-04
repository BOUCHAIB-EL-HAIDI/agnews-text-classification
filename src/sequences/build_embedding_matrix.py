
import sys
from pathlib import Path
import json
import numpy as np
from gensim.models import KeyedVectors

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

SEQUENCE_PATH = PROJECT_ROOT / "data" / "processed" / "glove_sequences"
VOCAB_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "representation"
    / "glove_model"
    / "vocabulary.json"
)
GLOVE_PATH = PROJECT_ROOT / "models" / "embeddings" / "glove.model"

OUTPUT_PATH = SEQUENCE_PATH / "embedding_matrix.npy"

PAD_ID = 0
UNK_ID = 1


def build_embedding_matrix():
    with open(VOCAB_PATH, "r", encoding="utf-8") as f:
        vocabulary = json.load(f)

    words = sorted(vocabulary)
    word_to_id = {word: index + 2 for index, word in enumerate(words)}

    glove = KeyedVectors.load(str(GLOVE_PATH), mmap="r")

    embedding_dim = glove.vector_size
    vocab_size = len(word_to_id) + 2

    embedding_matrix = np.zeros(
        (vocab_size, embedding_dim),
        dtype=np.float32
    )

    found = 0
    missing = 0
    available_vectors = []

    for word, word_id in word_to_id.items():
        if word in glove:
            vector = glove[word]
            embedding_matrix[word_id] = vector
            available_vectors.append(vector)
            found += 1
        else:
            missing += 1

    if available_vectors:
        unknown_vector = np.mean(available_vectors, axis=0)
    else:
        raise ValueError("No vocabulary words were found in GloVe.")

    embedding_matrix[UNK_ID] = unknown_vector

    np.save(OUTPUT_PATH, embedding_matrix)

    print("Embedding matrix created successfully!")
    print(f"Shape: {embedding_matrix.shape}")
    print(f"Embedding dimension: {embedding_dim}")
    print(f"Words found in GloVe: {found}")
    print(f"Words missing from GloVe: {missing}")
    print(f"Coverage: {found / len(word_to_id) * 100:.2f}%")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    build_embedding_matrix()
