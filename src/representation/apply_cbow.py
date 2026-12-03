
from datasets import load_from_disk
from gensim.models import Word2Vec
import numpy as np
from pathlib import Path


def main():
    dataset = load_from_disk("data/processed/final")
    model = Word2Vec.load("models/word2vec/cbow.model")

    output_dir = Path("data/processed/representation/cbow")
    output_dir.mkdir(parents=True, exist_ok=True)

    for split in ["train", "validation", "test"]:
        articles = dataset[split]["lemmatized_tokens"]

        sequences = []

        for article in articles:
            vectors = [
                model.wv[word]
                for word in article
                if word in model.wv
            ]

            sequences.append(np.array(vectors, dtype=np.float32))

        np.save(output_dir / f"{split}.npy", np.array(sequences, dtype=object))

        print(f"{split}: {len(sequences)} articles")

    print("CBOW representation completed")


if __name__ == "__main__":
    main()


from datasets import load_from_disk
from gensim.models import Word2Vec
import numpy as np
from pathlib import Path


def main():
    dataset = load_from_disk("data/processed/final")
    model = Word2Vec.load("models/word2vec/cbow.model")

    output_dir = Path("data/processed/representation/cbow")

    output_dir.mkdir(parents=True, exist_ok=True)

    for split in ["train", "validation", "test"]:
        articles = dataset[split]["lemmatized_tokens"]

        sequences = []

        for article in articles:
            vectors = [
                model.wv[word]
                for word in article
                if word in model.wv
            ]

            sequences.append(np.array(vectors, dtype=np.float32))

        np.save(output_dir / f"{split}.npy", np.array(sequences, dtype=object))

        print(f"{split}: {len(sequences)} articles")

    print("CBOW representation completed")


if __name__ == "__main__":
    main()
