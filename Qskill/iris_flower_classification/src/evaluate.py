"""
evaluate.py
Evaluates the trained model and generates performance metrics and plots.
"""

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, confusion_matrix


def evaluate_model(model, X_test, y_test, target_names, output_dir="outputs"):
    """
    Evaluate classification model and save confusion matrix plot.
    
    Parameters:
        model: Trained classifier.
        X_test: Test features.
        y_test: True test labels.
        target_names (list): Human-readable class names.
        output_dir (str): Directory to save plots.
    
    Returns:
        metrics (dict): Dictionary of evaluation metrics.
    """
    y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    # Use weighted average for multi-class precision
    prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    cm = confusion_matrix(y_test, y_pred)
    
    print("=" * 50)
    print("Model Evaluation Results")
    print("=" * 50)
    print(f"Accuracy  : {acc:.4f}")
    print(f"Precision : {prec:.4f}")
    print("Confusion Matrix:")
    print(cm)
    print("=" * 50)
    
    # Save confusion matrix heatmap
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=target_names, yticklabels=target_names)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    cm_path = f"{output_dir}/confusion_matrix.png"
    plt.savefig(cm_path)
    plt.close()
    print(f"Confusion matrix saved to: {cm_path}")
    
    metrics = {
        "accuracy": acc,
        "precision": prec,
        "confusion_matrix": cm
    }
    return metrics

