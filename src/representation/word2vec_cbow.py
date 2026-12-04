
from datasets import load_from_disk
from gensim.models import Word2Vec
from pathlib import Path


def main():
    dataset = load_from_disk("data/processed/final")

    sentences = dataset["train"]["lemmatized_tokens"]

    model = Word2Vec(
        sentences=sentences,
        vector_size=100,
        window=5,
        min_count=2,
        sg=0,
        epochs=10
    )

    Path("models/word2vec").mkdir(parents=True, exist_ok=True)

    model.save("models/word2vec/cbow.model")

    print("CBOW training completed")
    print("Vocabulary size:", len(model.wv))


if __name__ == "__main__":
    main()
