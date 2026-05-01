"""
data_loader.py
Loads the Iris dataset from scikit-learn and returns a clean pandas DataFrame.
"""

import pandas as pd
from sklearn.datasets import load_iris


def load_iris_dataset():
    """
    Load the Iris dataset and return a pandas DataFrame with feature names and target labels.
    
    Returns:
        df (pd.DataFrame): Dataset with features and a 'target' column.
        target_names (list): Human-readable species names.
    """
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df['target'] = iris.target
    target_names = list(iris.target_names)
    return df, target_names


if __name__ == "__main__":
    df, names = load_iris_dataset()
    print("Iris Dataset Loaded Successfully!")
    print(f"Shape: {df.shape}")
    print(f"Target classes: {names}")
    print(df.head())

