"""
data_loader.py
Downloads and loads the SMS Spam Collection dataset.
"""

import os
import urllib.request
import pandas as pd

DATA_URL = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
DATA_PATH = "data/sms_spam.csv"


def download_data(url=DATA_URL, dest=DATA_PATH):
    """Download dataset if it doesn't exist locally."""
    if not os.path.exists(dest):
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        print(f"Downloading dataset from {url} ...")
        urllib.request.urlretrieve(url, dest)
        print(f"Saved to {dest}")
    else:
        print(f"Dataset already exists at {dest}")


def load_spam_dataset():
    """
    Load the SMS Spam dataset as a pandas DataFrame.
    
    Returns:
        df (pd.DataFrame): DataFrame with columns 'label' and 'message'.
    """
    download_data()
    df = pd.read_csv(DATA_PATH, sep='\t', header=None, names=['label', 'message'])
    return df


if __name__ == "__main__":
    df = load_spam_dataset()
    print("Spam Dataset Loaded Successfully!")
    print(f"Shape: {df.shape}")
    print(df.head())
    print(df['label'].value_counts())

