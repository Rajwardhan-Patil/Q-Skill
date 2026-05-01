"""
model.py
Defines and trains a Logistic Regression classifier for Iris classification.
"""

from sklearn.linear_model import LogisticRegression


def train_model(X_train, y_train, random_state=42):
    """
    Train a Logistic Regression classifier.
    
    Parameters:
        X_train (np.ndarray): Scaled training features.
        y_train (pd.Series): Training labels.
        random_state (int): Seed for reproducibility.
    
    Returns:
        model (LogisticRegression): Trained classifier.
    """
    model = LogisticRegression(max_iter=200, random_state=random_state)
    model.fit(X_train, y_train)
    return model

