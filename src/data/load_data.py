
from pathlib import Path

from datasets import load_dataset, load_from_disk


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "ag_news"


def load_ag_news():

    if RAW_DATA_PATH.exists():
        print("Loading AG News from local storage...")
        dataset = load_from_disk(str(RAW_DATA_PATH))

    else:
        print("Downloading AG News from Hugging Face...")
        dataset = load_dataset("fancyzhx/ag_news")

        print("Saving original dataset...")
        dataset.save_to_disk(str(RAW_DATA_PATH))

    return dataset


if __name__ == "__main__":

    dataset = load_ag_news()

    print("\nRaw dataset saved successfully!")
    print(dataset)

    print("\nTraining example:")
    print(dataset["train"][0])

    print("\nTesting example:")
    print(dataset["test"][0])
