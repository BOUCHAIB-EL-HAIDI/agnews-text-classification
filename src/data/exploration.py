
import pandas as pd

from load_data import load_ag_news


def explore_dataset(dataset):
    train_df = dataset["train"].to_pandas()
    test_df = dataset["test"].to_pandas()

    print("TRAINING DATA")
    print("Shape:", train_df.shape)
    print("\nData types:")
    print(train_df.dtypes)

    print("\nMissing values:")
    print(train_df.isnull().sum())

    print("\nDuplicate articles:")
    print(train_df["text"].duplicated().sum())

    print("\nCategory distribution:")
    print(train_df["label"].value_counts().sort_index())

    print("\nTEST DATA")
    print("Shape:", test_df.shape)
    print("\nMissing values:")
    print(test_df.isnull().sum())


def analyze_text_length(dataset):
    train_df = dataset["train"].to_pandas()

    train_df["character_count"] = train_df["text"].apply(len)
    train_df["word_count"] = train_df["text"].apply(lambda x: len(x.split()))

    print("\nTEXT LENGTH ANALYSIS")

    print("\nCharacter count:")
    print(train_df["character_count"].describe())

    print("\nWord count:")
    print(train_df["word_count"].describe())


if __name__ == "__main__":
    dataset = load_ag_news()
    explore_dataset(dataset)
    analyze_text_length(dataset)
