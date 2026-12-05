
import json
from pathlib import Path

import numpy as np
from tensorflow.keras.models import load_model

from src.preprocessing.normalization import normalize_text
from src.preprocessing.word_tokenization import tokenize_text
from src.preprocessing.stop_words import remove_stop_words
from src.preprocessing.lemmatization import (
    lemmatize_tokens,
    ensure_nltk_resources
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "models" / "lstm" / "best_lstm.keras"

SEQUENCE_PATH = (
    PROJECT_ROOT / "data" / "processed" / "glove_sequences"
)

VOCAB_PATH = SEQUENCE_PATH / "word_vocabulary.json"
CONFIG_PATH = SEQUENCE_PATH / "sequence_config.json"
SPECIAL_TOKENS_PATH = SEQUENCE_PATH / "special_tokens.json"

CATEGORIES = [
    "World",
    "Sports",
    "Business",
    "Sci/Tech"
]


def load_artifacts():

    ensure_nltk_resources()

    model = load_model(MODEL_PATH)

    with open(VOCAB_PATH, encoding="utf-8") as f:
        vocabulary = json.load(f)

    with open(CONFIG_PATH, encoding="utf-8") as f:
        config = json.load(f)

    with open(SPECIAL_TOKENS_PATH, encoding="utf-8") as f:
        special_tokens = json.load(f)

    return model, vocabulary, config, special_tokens


def preprocess_article(title, description, vocabulary, config, special_tokens):

    text = f"{title} {description}"

    # Apply the same preprocessing used during training
    normalized_text = normalize_text(text)
    tokens = tokenize_text(normalized_text)
    filtered_tokens = remove_stop_words(tokens)
    lemmatized_tokens = lemmatize_tokens(filtered_tokens)

    # Convert words into numerical IDs
    unk_id = special_tokens["[UNK]"]
    pad_id = special_tokens["[PAD]"]

    sequence = [
        vocabulary.get(word, unk_id)
        for word in lemmatized_tokens
    ]

    # Truncate or pad to the required length
    max_length = config["max_sequence_length"]

    sequence = sequence[:max_length]
    sequence += [pad_id] * (max_length - len(sequence))

    return np.array([sequence], dtype=np.int32)


def predict_article(title, description, model, vocabulary, config, special_tokens):

    sequence = preprocess_article(
        title,
        description,
        vocabulary,
        config,
        special_tokens
    )

    probabilities = model.predict(sequence, verbose=0)[0]

    predicted_index = int(np.argmax(probabilities))

    return CATEGORIES[predicted_index], probabilities
