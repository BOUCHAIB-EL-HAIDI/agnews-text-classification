
import sys
from pathlib import Path

from datasets import load_from_disk
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.normalization import normalize_dataset


VOCAB_SIZE = 8000


def train_bpe_tokenizer(training_texts):

    tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()

    trainer = BpeTrainer(
        vocab_size=VOCAB_SIZE,
        special_tokens=["[UNK]"]
    )

    tokenizer.train_from_iterator(
        training_texts,
        trainer=trainer
    )

    return tokenizer


if __name__ == "__main__":

    # Load the new dataset splits
    print("Loading dataset splits...")
    dataset = load_from_disk(
        str(PROJECT_ROOT / "data" / "processed" / "splits")
    )

    # Normalize training data only
    print("\nNormalizing training data...")
    normalized_train = normalize_dataset(dataset["train"])

    # Train BPE using training articles only
    print("\nTraining BPE tokenizer...")
    training_texts = normalized_train["normalized_text"]

    tokenizer = train_bpe_tokenizer(training_texts)

    # Save the trained tokenizer
    tokenizer_path = PROJECT_ROOT / "models" / "tokenizers" / "bpe.json"
    tokenizer_path.parent.mkdir(parents=True, exist_ok=True)

    tokenizer.save(str(tokenizer_path))

    # Display results
    print("\nBPE tokenizer trained successfully!")
    print("Training articles:", len(training_texts))
    print("Vocabulary size:", tokenizer.get_vocab_size())
    print("Saved tokenizer to:", tokenizer_path)
