import sys
from pathlib import Path
import json
import numpy as np
from tokenizers import Tokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from src.representation.bow import PROJECT_ROOT, load_processed_data

OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "sequences"
BPE_PATH = PROJECT_ROOT / "models" / "tokenizers" / "bpe.json"
TOKENIZER_PATH = PROJECT_ROOT / "models" / "tokenizers" / "bpe_with_special_tokens.json"

MAX_SEQUENCE_LENGTH = 300
PAD_TOKEN = "[PAD]"
UNK_TOKEN = "[UNK]"


def run_sequences_pipeline():
    tokenizer = Tokenizer.from_file(str(BPE_PATH))
    unk_id = tokenizer.token_to_id(UNK_TOKEN)
    if unk_id is None:
        raise ValueError("[UNK] token not found!")
    if tokenizer.token_to_id(PAD_TOKEN) is None:
        tokenizer.add_special_tokens([PAD_TOKEN])
    pad_id = tokenizer.token_to_id(PAD_TOKEN)
    dataset = load_processed_data()
    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
    TOKENIZER_PATH.parent.mkdir(parents=True, exist_ok=True)
    for split_name, split_data in dataset.items():
        sequences = split_data["input_ids"]
        labels = np.array(split_data["label"], dtype=np.int32)
        sequences = [
            sequence[:MAX_SEQUENCE_LENGTH] +
            [pad_id] * (MAX_SEQUENCE_LENGTH - len(sequence[:MAX_SEQUENCE_LENGTH]))
            for sequence in sequences
        ]
        X = np.array(sequences, dtype=np.int32)
        np.save(OUTPUT_PATH / f"X_{split_name}.npy", X)
        np.save(OUTPUT_PATH / f"y_{split_name}.npy", labels)
        print(f"{split_name}: X={X.shape}, y={labels.shape}")
    tokenizer.save(str(TOKENIZER_PATH))
    vocabulary = dict(sorted(tokenizer.get_vocab().items(), key=lambda item: item[1]))
    with open(OUTPUT_PATH / "vocabulary.json", "w", encoding="utf-8") as f:
        json.dump(vocabulary, f, ensure_ascii=False, indent=4)
    config = {
        "vocab_size": tokenizer.get_vocab_size(),
        "unk_id": unk_id,
        "pad_id": pad_id,
        "max_sequence_length": MAX_SEQUENCE_LENGTH
    }
    with open(OUTPUT_PATH / "sequence_config.json", "w") as f:
        json.dump(config, f, indent=4)
    print("\nSequences pipeline completed successfully!")
    print(f"Vocabulary size: {tokenizer.get_vocab_size()}")
    print(f"UNK ID: {unk_id} | PAD ID: {pad_id}")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    run_sequences_pipeline()
