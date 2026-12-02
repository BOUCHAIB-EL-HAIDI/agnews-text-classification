
import nltk
from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet


BATCH_SIZE = 1000

lemmatizer = WordNetLemmatizer()


def ensure_nltk_resources():
    resources = [
        ("corpora/wordnet", "wordnet"),
        ("taggers/averaged_perceptron_tagger_eng",
         "averaged_perceptron_tagger_eng")
    ]

    for path, package in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(package, quiet=True)


def get_wordnet_pos(tag):
    if tag.startswith("J"):
        return wordnet.ADJ
    elif tag.startswith("V"):
        return wordnet.VERB
    elif tag.startswith("R"):
        return wordnet.ADV
    else:
        return wordnet.NOUN


def lemmatize_tokens(tokens):
    tagged_tokens = nltk.pos_tag(tokens)

    return [
        lemmatizer.lemmatize(word, get_wordnet_pos(tag))
        for word, tag in tagged_tokens
    ]


def process_dataset(dataset):
    ensure_nltk_resources()

    def lemmatize_batch(batch):
        return {
            "lemmatized_tokens": [
                lemmatize_tokens(tokens)
                for tokens in batch["tokens_without_stopwords"]
            ]
        }

    return dataset.map(
        lemmatize_batch,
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

    # Apply lemmatization
    print("\nApplying lemmatization...")
    lemmatized = process_dataset(filtered)

    # Display results
    original_tokens = lemmatized[0]["tokens_without_stopwords"]
    lemmatized_tokens = lemmatized[0]["lemmatized_tokens"]

    print("\nLemmatization test successful!")
    print(f"Number of articles: {len(lemmatized)}")

    print("\nOriginal tokens:")
    print(original_tokens)

    print("\nLemmatized tokens:")
    print(lemmatized_tokens)

    print("\nOriginal token count:", len(original_tokens))
    print("Lemmatized token count:", len(lemmatized_tokens))
