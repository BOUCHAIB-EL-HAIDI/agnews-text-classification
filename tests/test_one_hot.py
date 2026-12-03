
from datasets import load_from_disk
from scipy.sparse import load_npz
import numpy as np
import json

dataset = load_from_disk("data/processed/final")

matrix = load_npz("data/processed/one_hot/train.npz")
offsets = np.load("data/processed/one_hot/train_offsets.npy")

with open("data/processed/one_hot/vocabulary.json") as f:
    vocabulary = json.load(f)

# Select the first article
start = offsets[0]
end = offsets[1]

article_matrix = matrix[start:end]

# Reconstruct words
word_ids = article_matrix.argmax(axis=1).A1
reconstructed = [vocabulary[i] for i in word_ids]

original = dataset["train"]["lemmatized_tokens"][0]

print("\nOriginal article tokens:")
print(original[:15])

print("\nOne-Hot vectors (first 5 words):")
print(article_matrix[:5].toarray())

print("\nReconstructed tokens:")
print(reconstructed[:15])

print("\nReconstruction successful:", original == reconstructed)
print("Article vector shape:", article_matrix.shape)
