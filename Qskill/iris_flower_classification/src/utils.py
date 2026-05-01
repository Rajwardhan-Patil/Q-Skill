"""
utils.py
Utility functions for saving models and plots.
"""

import os
import pickle
import matplotlib.pyplot as plt


def save_model(model, filepath):
    """
    Save a trained model to a .pkl file.
    
    Parameters:
        model: Trained sklearn model.
        filepath (str): Destination path (e.g., 'models/iris_model.pkl').
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'wb') as f:
        pickle.dump(model, f)
    print(f"Model saved to: {filepath}")


def save_plot(fig, filepath):
    """
    Save a matplotlib figure to the specified path.
    
    Parameters:
        fig: Matplotlib figure object.
        filepath (str): Destination path (e.g., 'outputs/plot.png').
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    fig.savefig(filepath)
    plt.close(fig)
    print(f"Plot saved to: {filepath}")

