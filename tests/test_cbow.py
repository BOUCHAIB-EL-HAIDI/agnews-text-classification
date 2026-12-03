
from gensim.models import Word2Vec

model = Word2Vec.load("models/word2vec/cbow.model")

# Get a word vector
word = "business"
vector = model.wv[word]

print("Word:", word)
print("Embedding:", vector)
print("Vector shape:", vector.shape)

# Find similar words
similar_words = model.wv.most_similar("business", topn=5)

print("\nSimilar words:")
for word, score in similar_words:
    print(word, score)
