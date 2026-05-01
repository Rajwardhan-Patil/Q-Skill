"""
preprocessing.py
Handles train/test split and feature scaling for the Iris dataset.
"""

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pandas as pd


def preprocess_data(df, target_col='target', test_size=0.2, random_state=42):
    """
    Split dataset into train/test and apply StandardScaler.
    
    Parameters:
        df (pd.DataFrame): Full dataset including target column.
        target_col (str): Name of the target column.
        test_size (float): Fraction of data to reserve for testing.
        random_state (int): Seed for reproducibility.
    
    Returns:
        X_train_scaled (np.ndarray): Scaled training features.
        X_test_scaled (np.ndarray): Scaled testing features.
        y_train (pd.Series): Training labels.
        y_test (pd.Series): Testing labels.
        scaler (StandardScaler): Fitted scaler object.
    """
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler

