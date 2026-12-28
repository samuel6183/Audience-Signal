"""TF-IDF content feature extraction."""
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


def build_content_matrix(items: pd.DataFrame, max_features: int = 3000):
    required = {"title", "topic", "description"}
    missing = required.difference(items.columns)
    if missing:
        raise ValueError(f"Missing content columns: {sorted(missing)}")
    if items.empty:
        raise ValueError("Cannot vectorise an empty content catalogue.")
    text = items[["title", "topic", "description"]].fillna("").astype(str).agg(" ".join, axis=1)
    vectorizer = TfidfVectorizer(
        lowercase=True, stop_words="english", ngram_range=(1, 2), max_features=max_features
    )
    return vectorizer, vectorizer.fit_transform(text)
