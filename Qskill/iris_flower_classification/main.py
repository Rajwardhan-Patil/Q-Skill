"""
main.py
End-to-end pipeline for Iris Flower Classification.
Steps: Load -> EDA -> Preprocess -> Train -> Evaluate -> Save Model
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.data_loader import load_iris_dataset
from src.preprocessing import preprocess_data
from src.model import train_model
from src.evaluate import evaluate_model
from src.utils import save_model, save_plot


# Ensure directories exist
os.makedirs("outputs", exist_ok=True)
os.makedirs("models", exist_ok=True)
os.makedirs("data", exist_ok=True)
os.makedirs("notebooks", exist_ok=True)


def run_iris_pipeline():
    print("\n===== IRIS FLOWER CLASSIFICATION =====\n")
    
    # Step 1: Load Data
    df, target_names = load_iris_dataset()
    df.to_csv("data/iris.csv", index=False)
    print(f"Dataset loaded. Shape: {df.shape}")
    print(f"Classes: {target_names}\n")
    
    # Step 2: EDA - Save plots
    # Histograms
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for idx, col in enumerate(df.columns[:-1]):
        ax = axes[idx // 2][idx % 2]
        for target, name in enumerate(target_names):
            subset = df[df['target'] == target]
            ax.hist(subset[col], alpha=0.5, label=name, bins=15)
        ax.set_title(f"Distribution of {col}")
        ax.set_xlabel(col)
        ax.set_ylabel("Frequency")
        ax.legend()
    plt.tight_layout()
    save_plot(fig, "outputs/feature_histograms.png")
    
    # Pairplot subset for speed
    pair_df = df.copy()
    pair_df['species'] = pair_df['target'].map(lambda x: target_names[x])
    g = sns.pairplot(pair_df, hue='species', diag_kind='kde', height=2.5)
    g.fig.savefig("outputs/pairplot.png")
    plt.close()
    print("EDA plots saved to outputs/")
    
    # Step 3: Preprocess
    X_train, X_test, y_train, y_test, scaler = preprocess_data(df)
    print("Preprocessing complete. Data scaled and split.\n")
    
    # Step 4: Train Model
    model = train_model(X_train, y_train)
    print("Model training complete.\n")
    
    # Step 5: Evaluate
    metrics = evaluate_model(model, X_test, y_test, target_names, output_dir="outputs")
    
    # Step 6: Save Model
    save_model(model, "models/iris_model.pkl")
    
    print("\n===== PIPELINE FINISHED SUCCESSFULLY =====")


if __name__ == "__main__":
    run_iris_pipeline()

