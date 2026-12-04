
from pathlib import Path
import numpy as np
import joblib
from datasets import load_from_disk
from sklearn.feature_extraction.text import CountVectorizer
from scipy.sparse import save_npz

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "final"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "representation" / "bow"
MODEL_PATH = PROJECT_ROOT / "models" / "vectorizers" / "bow_vectorizer.pkl"

MAX_FEATURES = 20000
MIN_DF = 2
MAX_DF = 0.95


def load_processed_data():
    print("Loading processed AG News dataset...")
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    return load_from_disk(str(DATA_PATH))

def prepare_texts(dataset):
    texts = {}
    labels = {}
    for split_name, split_data in dataset.items():
        texts[split_name] = [
            " ".join(tokens)
            for tokens in split_data["lemmatized_tokens"]
        ]
        labels[split_name] = np.asarray(split_data["label"], dtype=np.int64)
    return texts, labels

def build_bow_vectorizer():
    vectorizer = CountVectorizer(
        max_features=MAX_FEATURES,
        min_df=MIN_DF,
        max_df=MAX_DF,
        lowercase=False,
        dtype=np.int32
    )
    return vectorizer

def apply_vectorizer(vectorizer, texts, name):
    print(f"\nFitting {name} on training data...")
    X_train = vectorizer.fit_transform(texts["train"])
    print("Transforming validation data...")
    X_validation = vectorizer.transform(texts["validation"])
    print("Transforming test data...")
    X_test = vectorizer.transform(texts["test"])
    matrices = {
        "train": X_train,
        "validation": X_validation,
        "test": X_test
    }
    return matrices

def save_results(matrices, labels, vectorizer, OUTPUT_PATH, MODEL_PATH):
    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    for split_name, matrix in matrices.items():
        save_npz(OUTPUT_PATH / f"X_{split_name}.npz", matrix)
        np.save(OUTPUT_PATH / f"y_{split_name}.npy", labels[split_name])
    joblib.dump(vectorizer, MODEL_PATH)
    print("\nResults saved successfully!")

def display_results(matrices, vectorizer, texts, name):
    print(f"\n========== {name} RESULTS ==========")
    print("\nVocabulary size:")
    print(len(vectorizer.vocabulary_))
    print("\nDataset dimensions:")
    for split_name, matrix in matrices.items():
        print(
            f"{split_name}: "
            f"{matrix.shape[0]} articles × "
            f"{matrix.shape[1]} features"
        )
    print("\nFirst 20 vocabulary words:")
    print(vectorizer.get_feature_names_out()[:20])
    print("\nFirst article:")
    print(texts["train"][0])
    print(f"\n{name} vector:")
    print(matrices["train"][0].toarray())
    print("\nNumber of non-zero features:")
    print(matrices["train"][0].nnz)
    print("\nNumber of words in first article:")
    print(len(texts["train"][0].split()))

def run_bow_pipeline():
    dataset = load_processed_data()
    texts, labels = prepare_texts(dataset)
    vectorizer = build_bow_vectorizer()
    matrices = apply_vectorizer(vectorizer, texts, name="Bag of Words")
    save_results(matrices, labels, vectorizer, OUTPUT_PATH, MODEL_PATH)
    display_results(matrices, vectorizer, texts, name="BAG OF WORDS")
    print("\nBag of Words pipeline completed successfully!")
    print("\nSaved representations to:")
    print(OUTPUT_PATH)
    print("\nSaved vectorizer to:")
    print(MODEL_PATH)

if __name__ == "__main__":
    run_bow_pipeline()