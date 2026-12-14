"""Text preprocessing pipelines kept strictly separate for Transformer input vs. EDA."""

from __future__ import annotations

import re
from typing import Tuple

import pandas as pd

LABEL_TO_ID = {"ham": 0, "spam": 1}
ID_TO_LABEL = {0: "Ham", 1: "Spam"}

# Minimal fallback stopwords if NLTK corpora cannot be downloaded offline
FALLBACK_STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "as", "at", "be", "because", "been", "before", "being", "below",
    "between", "both", "but", "by", "can", "did", "do", "does", "doing", "down",
    "during", "each", "few", "for", "from", "further", "had", "has", "have",
    "having", "he", "her", "here", "hers", "herself", "him", "himself", "his",
    "how", "i", "if", "in", "into", "is", "it", "its", "itself", "just", "me",
    "more", "most", "my", "myself", "no", "nor", "not", "now", "of", "off", "on",
    "once", "only", "or", "other", "our", "ours", "ourselves", "out", "over",
    "own", "s", "same", "she", "should", "so", "some", "such", "t", "than",
    "that", "the", "their", "theirs", "them", "themselves", "then", "there",
    "these", "they", "this", "those", "through", "to", "too", "under", "until",
    "up", "very", "was", "we", "were", "what", "when", "where", "which", "while",
    "who", "whom", "why", "will", "with", "you", "your", "yours", "yourself",
    "yourselves", "ll", "re", "ve", "don", "didn", "doesn", "isn", "wasn", "won",
    "im", "ur", "u", "ok", "lt", "gt", "amp",
}


def clean_text_for_transformer(text: object) -> str:
    """Normalize whitespace while preserving words, punctuation, and sentence context.

    DistilBERT relies on contextual tokens, punctuation cues, and function words,
    so stopword removal, stemming, and lemmatization are intentionally omitted.
    """
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    cleaned = re.sub(r"\s+", " ", str(text)).strip()
    return cleaned


def preprocess_for_transformer(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
    """Clean raw SMS dataframe, encode labels (ham=0, spam=1), and deduplicate.

    Deduplication is performed before splitting train/test to prevent identical
    SMS messages from leaking across evaluation splits.
    """
    df = raw_df.copy()
    initial_rows = len(df)

    # Drop missing labels/messages and keep only valid binary labels
    df = df.dropna(subset=["label", "message"]).copy()
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df = df[df["label"].isin(LABEL_TO_ID.keys())].copy()
    after_missing_filter = len(df)

    # Normalize whitespace without stripping contextual language cues
    df["message"] = df["message"].map(clean_text_for_transformer)
    df = df[df["message"].str.len() > 0].copy()
    after_empty_filter = len(df)

    # Encode labels numerically
    df["label_id"] = df["label"].map(LABEL_TO_ID).astype(int)

    # Remove duplicate messages to eliminate train/test leakage
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["message"], keep="first").reset_index(drop=True)
    duplicates_removed = before_dedup - len(df)

    cleaned_counts = df["label"].value_counts().to_dict()
    stats = {
        "initial_rows": int(initial_rows),
        "missing_or_invalid_removed": int(initial_rows - after_missing_filter),
        "empty_messages_removed": int(after_missing_filter - after_empty_filter),
        "duplicates_removed": int(duplicates_removed),
        "cleaned_total_rows": int(len(df)),
        "cleaned_ham_count": int(cleaned_counts.get("ham", 0)),
        "cleaned_spam_count": int(cleaned_counts.get("spam", 0)),
    }
    return df, stats


def get_eda_stopwords() -> set[str]:
    """Load English stopwords from NLTK, downloading quietly if needed, with fallback."""
    try:
        import nltk
        from nltk.corpus import stopwords

        try:
            words = set(stopwords.words("english"))
        except LookupError:
            nltk.download("stopwords", quiet=True)
            words = set(stopwords.words("english"))
        # Add common SMS shorthand noise tokens for clearer EDA word charts
        words.update({"u", "ur", "im", "lt", "gt", "amp", "2", "4"})
        return words
    except Exception:  # noqa: BLE001 - safe offline fallback
        return set(FALLBACK_STOPWORDS)


def tokenize_for_eda(text: str, stop_words: set[str] | None = None) -> list[str]:
    """Tokenize and filter text strictly for EDA word-frequency analysis.

    This function must NEVER be used to preprocess inputs for DistilBERT.
    """
    stops = stop_words if stop_words is not None else get_eda_stopwords()
    tokens = re.findall(r"[a-z]{2,}", str(text).lower())
    return [tok for tok in tokens if tok not in stops]
