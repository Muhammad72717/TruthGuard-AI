import re
import numpy as np

FEATURE_NAMES = [
    "word_count", "sentence_count", "avg_word_length", "avg_sentence_length",
    "exclamation_count", "question_count", "uppercase_ratio", "digit_ratio",
    "pronoun_ratio", "modal_ratio", "hedge_ratio", "sentiment_lexicon_balance"
]

PRONOUNS = {"i","we","you","he","she","they","it","my","our","your","their","me","us","them"}
MODALS = {"may","might","could","would","should","must","can","cannot"}
HEDGES = {"allegedly","apparently","possibly","perhaps","reportedly","seemingly","unconfirmed"}
POSITIVE = {"good","great","positive","success","benefit","safe","happy","improve","excellent"}
NEGATIVE = {"bad","terrible","negative","failure","danger","unsafe","angry","worse","crisis"}

def linguistic_features(text: str) -> np.ndarray:
    text = str(text or "")
    words = re.findall(r"\b[\w']+\b", text.lower())
    sentences = [s for s in re.split(r"[.!?]+", text) if s.strip()]
    n_words = max(len(words), 1)
    n_sentences = max(len(sentences), 1)
    original_words = re.findall(r"\b[\w']+\b", text)
    uppercase = sum(1 for w in original_words if len(w) > 1 and w.isupper())
    digits = sum(ch.isdigit() for ch in text)
    positive = sum(w in POSITIVE for w in words)
    negative = sum(w in NEGATIVE for w in words)
    vals = [
        len(words),
        len(sentences),
        float(np.mean([len(w) for w in words])) if words else 0.0,
        len(words) / n_sentences,
        text.count("!"),
        text.count("?"),
        uppercase / max(len(original_words), 1),
        digits / max(len(text), 1),
        sum(w in PRONOUNS for w in words) / n_words,
        sum(w in MODALS for w in words) / n_words,
        sum(w in HEDGES for w in words) / n_words,
        (positive - negative) / n_words,
    ]
    return np.asarray(vals, dtype=np.float32)

def feature_vector(title: str, text: str) -> np.ndarray:
    return linguistic_features(f"{title or ''} {text or ''}")
