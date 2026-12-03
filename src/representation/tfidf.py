
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from bow import (
    PROJECT_ROOT, MAX_FEATURES, MIN_DF, MAX_DF, 
    load_processed_data, prepare_texts, 
    save_results, display_results, apply_vectorizer
)

OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "representation" / "tfidf"
MODEL_PATH = PROJECT_ROOT / "models" / "vectorizers" / "tfidf_vectorizer.pkl"


def build_tfidf_vectorizer():
    vectorizer = TfidfVectorizer(
        max_features=MAX_FEATURES,
        min_df=MIN_DF,
        max_df=MAX_DF,
        lowercase=False,
        dtype=np.float32
    )
    return vectorizer

def run_tfidf_pipeline():
    dataset = load_processed_data()
    texts, labels = prepare_texts(dataset)
    vectorizer = build_tfidf_vectorizer()
    matrices = apply_vectorizer(vectorizer, texts, name="TF-IDF")
    save_results(matrices, labels, vectorizer, OUTPUT_PATH, MODEL_PATH)
    display_results(matrices, vectorizer, texts, name="TF-IDF")
    print("\nTF-IDF pipeline completed successfully!")
    print("\nSaved representations to:")
    print(OUTPUT_PATH)
    print("\nSaved vectorizer to:")
    print(MODEL_PATH)

if __name__ == "__main__":
    run_tfidf_pipeline()
