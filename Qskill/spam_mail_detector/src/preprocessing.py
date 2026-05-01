"""
preprocessing.py
Text cleaning, stopwords removal, tokenization, and TF-IDF vectorization.
"""

import re
import nltk
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

# Ensure stopwords are available
nltk.download('stopwords', quiet=True)
from nltk.corpus import stopwords

STOPWORDS = set(stopwords.words('english'))


def clean_text(text):
    """
    Lowercase, remove non-alphabetic characters, and remove stopwords.
    
    Parameters:
        text (str): Raw text message.
    
    Returns:
        str: Cleaned text.
    """
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = text.split()
    tokens = [word for word in tokens if word not in STOPWORDS]
    return ' '.join(tokens)


def preprocess_data(df, test_size=0.2, random_state=42):
    """
    Clean text, vectorize with TF-IDF, and split into train/test.
    
    Parameters:
        df (pd.DataFrame): DataFrame with 'label' and 'message' columns.
        test_size (float): Fraction for test set.
        random_state (int): Seed for reproducibility.
    
    Returns:
        X_train, X_test, y_train, y_test, vectorizer
    """
    df['clean_message'] = df['message'].apply(clean_text)
    
    X = df['clean_message']
    y = df['label']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    vectorizer = TfidfVectorizer(max_features=3000)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    
    return X_train_tfidf, X_test_tfidf, y_train, y_test, vectorizer

