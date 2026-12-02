import pandas as pd
from pathlib import Path
from datasets import load_dataset

def load_ag_news():
    ds = load_dataset("fancyzhx/ag_news")
    return ds

def convert_to_dataframe(ds):
    train_df = ds["train"].to_pandas()
    test_df = ds["test"].to_pandas()
    return train_df, test_df

def analyse_data(ds):
    print(f"Shape: {ds.shape()}")
    print(f"5 first lignes: {ds.head()}")
    print(f"5 last lignes: {ds.tail()}")
    print(f"types: {ds.dtypes}")
    print("Info: ")
    ds.info()
    print(f"Describe: {ds.describe()}")

def upload_data(train_df, test_df):
    raw_dir = Path(__file__).resolve().parent.parent.parent / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    train_path = raw_dir / "train.csv"
    test_path = raw_dir / "test.csv"
    train_df.to_csv(train_path, index=False, encoding="utf-8")
    test_df.to_csv(test_path, index=False, encoding="utf-8")
    print(f"Saved {len(train_df)} train rows to {train_path}")
    print(f"Saved {len(test_df)} test rows to {test_path}")