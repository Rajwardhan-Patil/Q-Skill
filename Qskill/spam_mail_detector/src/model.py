"""
model.py
Trains a Multinomial Naive Bayes classifier for spam detection.
"""

from sklearn.naive_bayes import MultinomialNB


def train_model(X_train, y_train):
    """
    Train a Multinomial Naive Bayes classifier.
    
    Parameters:
        X_train: TF-IDF feature matrix.
        y_train: Labels.
    
    Returns:
        model (MultinomialNB): Trained classifier.
    """
    model = MultinomialNB()
    model.fit(X_train, y_train)
    return model

