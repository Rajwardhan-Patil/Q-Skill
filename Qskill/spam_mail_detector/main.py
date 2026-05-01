"""
main.py
End-to-end pipeline for Spam Mail Detection.
Steps: Load -> EDA -> Preprocess -> Train -> Evaluate -> Save Model & Vectorizer
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.data_loader import load_spam_dataset
from src.preprocessing import preprocess_data
from src.model import train_model
from src.evaluate import evaluate_model
from src.utils import save_model, save_vectorizer, save_plot


# Ensure directories exist
os.makedirs("outputs", exist_ok=True)
os.makedirs("models", exist_ok=True)
os.makedirs("data", exist_ok=True)
os.makedirs("notebooks", exist_ok=True)


def run_spam_pipeline():
    print("\n===== SPAM MAIL DETECTOR =====\n")
    
    # Step 1: Load Data
    df = load_spam_dataset()
    df.to_csv("data/sms_spam.csv", index=False)
    print(f"Dataset loaded. Shape: {df.shape}")
    print(df['label'].value_counts())
    print()
    
    # Step 2: EDA - Save class distribution plot
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.countplot(x='label', data=df, palette='viridis', ax=ax)
    ax.set_title("Class Distribution: Ham vs Spam")
    ax.set_xlabel("Label")
    ax.set_ylabel("Count")
    save_plot(fig, "outputs/class_distribution.png")
    
    # Message length distribution
    df['msg_length'] = df['message'].apply(len)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(data=df, x='msg_length', hue='label', bins=50, kde=True, ax=ax)
    ax.set_title("Message Length Distribution by Label")
    ax.set_xlabel("Message Length (characters)")
    save_plot(fig, "outputs/message_length_distribution.png")
    print("EDA plots saved to outputs/")
    
    # Step 3: Preprocess
    X_train, X_test, y_train, y_test, vectorizer = preprocess_data(df)
    print("Preprocessing complete. Text cleaned and TF-IDF applied.\n")
    
    # Step 4: Train Model
    model = train_model(X_train, y_train)
    print("Model training complete.\n")
    
    # Step 5: Evaluate
    metrics = evaluate_model(model, X_test, y_test, output_dir="outputs")
    
    # Step 6: Save Model & Vectorizer
    save_model(model, "models/spam_model.pkl")
    save_vectorizer(vectorizer, "models/tfidf_vectorizer.pkl")
    
    print("\n===== PIPELINE FINISHED SUCCESSFULLY =====")


if __name__ == "__main__":
    run_spam_pipeline()

