"""
utils.py
Utility functions for saving models, vectorizers, and plots.
"""

import os
import pickle
import matplotlib.pyplot as plt


def save_model(model, filepath):
    """
    Save a trained model to a .pkl file.
    
    Parameters:
        model: Trained model.
        filepath (str): Destination path.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'wb') as f:
        pickle.dump(model, f)
    print(f"Model saved to: {filepath}")


def save_vectorizer(vectorizer, filepath):
    """
    Save a fitted TF-IDF vectorizer to a .pkl file.
    
    Parameters:
        vectorizer: Fitted vectorizer.
        filepath (str): Destination path.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'wb') as f:
        pickle.dump(vectorizer, f)
    print(f"Vectorizer saved to: {filepath}")


def save_plot(fig, filepath):
    """
    Save a matplotlib figure to the specified path.
    
    Parameters:
        fig: Matplotlib figure object.
        filepath (str): Destination path.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    fig.savefig(filepath)
    plt.close(fig)
    print(f"Plot saved to: {filepath}")

