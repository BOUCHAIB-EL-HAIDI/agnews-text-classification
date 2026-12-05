
import sys
from pathlib import Path

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.predict import load_artifacts, predict_article


# Load model and preprocessing artifacts
model, vocabulary, config, special_tokens = load_artifacts()


# Test article
title = "NASA announces a new mission to explore Mars"

description = """
Scientists are preparing a new space mission
to study the surface and atmosphere of Mars.
"""


# Make prediction
category, probabilities = predict_article(
    title,
    description,
    model,
    vocabulary,
    config,
    special_tokens
)


# Display results
print("\nPredicted category:", category)

print("\nProbabilities:")

for name, probability in zip(
    ["World", "Sports", "Business", "Sci/Tech"],
    probabilities
):
    print(f"{name}: {probability * 100:.2f}%")
