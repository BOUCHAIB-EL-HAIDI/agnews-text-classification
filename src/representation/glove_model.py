
from pathlib import Path
from collections import Counter
import json
import numpy as np
import pickle
import gensim.downloader as api
from datasets import load_from_disk
from bow import PROJECT_ROOT, load_processed_data

OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "representation" / "glove_model"
MODEL_PATH = PROJECT_ROOT / "models" / "embeddings" / "glove.model"
VOCAB_PATH = OUTPUT_PATH / "vocabulary.json"

VECTOR_SIZE = 100
WINDOW_SIZE = 10
EPOCHS = 30
LEARNING_RATE = 0.05

MAX_VOCAB_SIZE = 20000
MIN_WORD_COUNT = 2

RANDOM_STATE = 42

def prepare_data(dataset):
    texts = {}
    labels = {}
    for split_name, split_data in dataset.items():
        texts[split_name] = [tokens if isinstance(tokens, list) else [] for tokens in split_data["lemmatized_tokens"]]
        labels[split_name] = np.asarray(split_data["label"], dtype=np.int64)
    return texts, labels

def build_vocabulary(train_texts):
    print("\nBuilding vocabulary...")
    word_counts = Counter(
        word
        for tokens in train_texts
        for word in tokens
    )
    filtered_words = [
        (word, count)
        for word, count in word_counts.items()
        if count >= MIN_WORD_COUNT
    ]
    filtered_words = sorted(
        filtered_words,
        key=lambda item: item[1],
        reverse=True
    )[:MAX_VOCAB_SIZE]
    vocabulary = {
        word for word, count in filtered_words
    }
    print(f"Vocabulary size: {len(vocabulary)}")
    return vocabulary

def filter_tokens(texts, vocabulary):
    filtered_texts = {}
    for split_name, documents in texts.items():
        filtered_texts[split_name] = [
            [
                word
                for word in tokens
                if word in vocabulary
            ]
            for tokens in documents
        ]
    return filtered_texts


def train_glove():
    print("\nLoading pretrained GloVe model...")
    glove = api.load("glove-wiki-gigaword-100")
    print("GloVe model loaded successfully!")
    print(f"Vocabulary size: {len(glove.key_to_index)}")
    print(f"Vector dimensions: {glove.vector_size}")
    return glove

def document_to_vector(tokens, glove):
    vectors = [
        glove[word]
        for word in tokens
        if word in glove.key_to_index
    ]
    if not vectors:
        return np.zeros(VECTOR_SIZE, dtype=np.float32)
    return np.mean(vectors, axis=0).astype(np.float32)

def transform_documents(texts, glove):
    matrices = {}
    for split_name, documents in texts.items():
        print(f"\nTransforming {split_name} data...")
        document_vectors = np.vstack([
            document_to_vector(tokens, glove)
            for tokens in documents
        ])
        matrices[split_name] = document_vectors
        print(f"{split_name}: {document_vectors.shape}")
    return matrices


def save_results(glove, matrices, labels, vocabulary):
    print("\nSaving results...")
    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    for split_name, matrix in matrices.items():
        np.save(OUTPUT_PATH / f"X_{split_name}.npy", matrix)
        np.save(OUTPUT_PATH / f"y_{split_name}.npy", labels[split_name])
    np.save(OUTPUT_PATH / "word_vectors.npy", glove.vectors)
    with open(VOCAB_PATH, "w", encoding="utf-8") as f:
        json.dump(sorted(vocabulary), f, ensure_ascii=False, indent=4)
    glove.save(str(MODEL_PATH))
    print("Results saved successfully!")

def display_results(glove, matrices, texts):
    print("\n========== GLOVE RESULTS ==========")
    print("\nEmbedding dimensions:")
    print(glove.vectors.shape)
    print("\nDataset dimensions:")
    for split_name, matrix in matrices.items():
        print(f"{split_name}: {matrix.shape}")
    example_word = "football"
    print(f"\nVector representation of '{example_word}':")
    if example_word in glove.key_to_index:
        print(glove[example_word])
    else:
        print(f"{example_word} not found.")
    print("\nMost similar words to football:")
    if example_word in glove.key_to_index:
        for word, score in glove.most_similar(example_word, topn=5):
            print(f"{word:15s} {score:.3f}")
    print("\nFirst document vector:")
    print(matrices["train"][0])

def run_glove_pipeline():
    dataset = load_processed_data()
    texts, labels = prepare_data(dataset)
    vocabulary = build_vocabulary(texts["train"])
    filtered_texts = filter_tokens(texts, vocabulary)
    glove = train_glove()
    matrices = transform_documents(filtered_texts, glove)
    save_results(glove, matrices, labels, vocabulary)
    display_results(glove, matrices, filtered_texts)
    print("\nGloVe pipeline completed successfully!")
    print(f"Results directory: {OUTPUT_PATH}")

if __name__ == "__main__":
    run_glove_pipeline()
