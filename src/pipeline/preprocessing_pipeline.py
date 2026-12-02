
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from datasets import load_from_disk, DatasetDict

from src.preprocessing.normalization import normalize_dataset
from src.preprocessing.word_tokenization import tokenize_dataset
from src.preprocessing.stop_words import process_dataset as remove_stop_words
from src.preprocessing.lemmatization import process_dataset as apply_lemmatization
from src.preprocessing.train_bpe_tokenizer import train_bpe_tokenizer
from src.preprocessing.apply_bpe_tokenizer import apply_bpe_tokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[2]

SPLITS_PATH = PROJECT_ROOT / "data" / "processed" / "splits"
FINAL_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "final"
TOKENIZER_PATH = PROJECT_ROOT / "models" / "tokenizers" / "bpe.json"


def run_preprocessing_pipeline():

    # 1. Load dataset splits
    print("\n1. Loading dataset splits...")

    dataset = load_from_disk(str(SPLITS_PATH))

    print("Train:", len(dataset["train"]))
    print("Validation:", len(dataset["validation"]))
    print("Test:", len(dataset["test"]))

    # 2. Normalize all splits
    print("\n2. Normalizing texts...")

    normalized_dataset = DatasetDict({
        split_name: normalize_dataset(split_data)
        for split_name, split_data in dataset.items()
    })

    # 3. Train BPE using training data only
    print("\n3. Training BPE tokenizer...")

    tokenizer = train_bpe_tokenizer(
        normalized_dataset["train"]["normalized_text"]
    )

    TOKENIZER_PATH.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(TOKENIZER_PATH))

    print("BPE vocabulary size:", tokenizer.get_vocab_size())

    # 4. Apply all preprocessing transformations
    processed_splits = {}

    for split_name, split_data in normalized_dataset.items():

        print(f"\nProcessing {split_name}...")

        # Word tokenization
        print("   Word tokenization...")
        data = tokenize_dataset(split_data)

        # Stop-word removal
        print("   Removing stop words...")
        data = remove_stop_words(data)

        # Lemmatization
        print("   Lemmatization...")
        data = apply_lemmatization(data)

        # BPE tokenization
        print("   BPE tokenization...")
        data = apply_bpe_tokenizer(data, tokenizer)

        processed_splits[split_name] = data

    # 5. Create final DatasetDict
    print("\n5. Creating final dataset...")

    final_dataset = DatasetDict(processed_splits)

    # 6. Save final dataset once
    print("\n6. Saving final dataset...")

    final_dataset.save_to_disk(str(FINAL_DATA_PATH))

    # 7. Display results
    print("\nPreprocessing pipeline completed successfully!")

    for split_name, split_data in final_dataset.items():
        print(f"\n{split_name}: {len(split_data)} articles")

    print("\nFinal columns:")
    print(final_dataset["train"].column_names)

    print("\nExample article:")
    print(final_dataset["train"][0]["text"])

    print("\nNormalized text:")
    print(final_dataset["train"][0]["normalized_text"])

    print("\nWord tokens:")
    print(final_dataset["train"][0]["tokens"])

    print("\nTokens without stop words:")
    print(final_dataset["train"][0]["tokens_without_stopwords"])

    print("\nLemmatized tokens:")
    print(final_dataset["train"][0]["lemmatized_tokens"])

    print("\nBPE tokens:")
    print(final_dataset["train"][0]["subword_tokens"])

    print("\nSaved dataset to:", FINAL_DATA_PATH)
    print("Saved BPE tokenizer to:", TOKENIZER_PATH)


if __name__ == "__main__":
    run_preprocessing_pipeline()
