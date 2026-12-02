import re
import nltk
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.corpus import wordnet
from transformers import AutoTokenizer

nltk.download("punkt_tab", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("averaged_perceptron_tagger_eng", quiet=True)

stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()

def tokenize_words(text):
    if not isinstance(text, str) or not text.strip():
        return []
    tokens = re.findall(r"\b\w+\b", text, flags=re.UNICODE)
    return tokens

def subword_tokenize(text, model_name="bert-base-uncased"):
    if not isinstance(text, str):
        return []
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    return tokenizer.tokenize(text)

def apply_stemming(tokens):
    if not isinstance(tokens, list):
        return []
    return [stemmer.stem(word) for word in tokens]

def get_wordnet_pos(tag):
    if tag.startswith("J"):
        return wordnet.ADJ
    elif tag.startswith("V"):
        return wordnet.VERB
    elif tag.startswith("N"):
        return wordnet.NOUN
    elif tag.startswith("R"):
        return wordnet.ADV
    return wordnet.NOUN

def apply_lemmatization(tokens):
    if not isinstance(tokens, list):
        return []
    pos_tags = nltk.pos_tag(tokens)
    return [
        lemmatizer.lemmatize(word, get_wordnet_pos(tag))
        for word, tag in pos_tags
    ]