"""Text tokenizer and TF-IDF feature vectorizer built from scratch.

Combines word unigrams, word bigrams, and character trigrams so the local
neural network stays resilient to casual voice transcripts and minor typos
(e.g. "opne chrom" still shares strong character n-gram overlap with "open chrome").
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, Iterable, List, Tuple

_CLEAN_RE = re.compile(r"[^a-z0-9\.\-\:/\+]+")
_MULTISPACE_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[a-z0-9]+")

STOP_FILLERS = {
    "um", "uh", "er", "ah", "like", "just", "please", "could", "would", "can",
    "hey", "ok", "okay", "jarvis", "assistant",
}


def normalize_text(text: str) -> str:
    """Lowercase and normalize whitespace while preserving useful punctuation."""
    text = text.lower().strip()
    text = text.replace("’", "'").replace("'", "")
    text = _CLEAN_RE.sub(" ", text)
    return _MULTISPACE_RE.sub(" ", text).strip()


def extract_features(text: str, use_char_ngrams: bool = True) -> List[str]:
    """Turn text into word unigrams, word bigrams, and optional char 3-grams."""
    norm = normalize_text(text)
    if not norm:
        return []

    words = _TOKEN_RE.findall(norm)
    features: List[str] = []

    # Preserve content words with higher signal; keep short verbs/commands too
    filtered = [w for w in words if w not in STOP_FILLERS] or words

    for w in filtered:
        features.append(f"w:{w}")

    # Word bigrams capture action pairs ("open chrome", "set timer", "take screenshot")
    for i in range(len(filtered) - 1):
        features.append(f"b:{filtered[i]}_{filtered[i + 1]}")

    # Character 3-grams give typo tolerance
    if use_char_ngrams:
        for w in filtered:
            if len(w) < 3:
                continue
            padded = f"<{w}>"
            for i in range(len(padded) - 2):
                features.append(f"c:{padded[i : i + 3]}")

    return features


class FeatureTokenizer:
    """Pure-Python vocabulary & TF-IDF sparse/dense feature encoder."""

    def __init__(self, min_freq: int = 1, max_features: int = 1600, use_char_ngrams: bool = True) -> None:
        self.min_freq = min_freq
        self.max_features = max_features
        self.use_char_ngrams = use_char_ngrams
        self.vocab: Dict[str, int] = {}
        self.idf: List[float] = []

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def fit(self, texts: Iterable[str]) -> "FeatureTokenizer":
        docs = [extract_features(t, self.use_char_ngrams) for t in texts]
        num_docs = max(len(docs), 1)
        doc_freq: Counter[str] = Counter()
        term_freq: Counter[str] = Counter()

        for feats in docs:
            term_freq.update(feats)
            doc_freq.update(set(feats))

        # Prioritize word features over rare char n-grams when capping vocab size
        def _sort_key(item: Tuple[str, int]) -> Tuple[int, int, str]:
            feat, freq = item
            is_word = 1 if feat.startswith(("w:", "b:")) else 0
            return (is_word, freq, feat)

        eligible = [(f, c) for f, c in term_freq.items() if c >= self.min_freq]
        eligible.sort(key=_sort_key, reverse=True)
        selected = eligible[: self.max_features]

        self.vocab = {feat: idx for idx, (feat, _) in enumerate(selected)}
        self.idf = [0.0] * len(self.vocab)
        for feat, idx in self.vocab.items():
            df = doc_freq[feat]
            self.idf[idx] = math.log((1.0 + num_docs) / (1.0 + df)) + 1.0
        return self

    def encode_sparse(self, text: str) -> Dict[int, float]:
        """Encode text into an L2-normalized sparse TF-IDF vector {index: weight}."""
        feats = extract_features(text, self.use_char_ngrams)
        if not feats or not self.vocab:
            return {}

        counts: Counter[int] = Counter()
        for feat in feats:
            idx = self.vocab.get(feat)
            if idx is not None:
                counts[idx] += 1

        if not counts:
            return {}

        vec: Dict[int, float] = {}
        norm_sq = 0.0
        for idx, count in counts.items():
            # Sublinear TF scaling avoids repeating a word dominating the signal
            weight = (1.0 + math.log(count)) * self.idf[idx]
            vec[idx] = weight
            norm_sq += weight * weight

        norm = math.sqrt(norm_sq) or 1.0
        for idx in vec:
            vec[idx] /= norm
        return vec

    def encode_dense(self, text: str) -> List[float]:
        """Encode text into a dense float list of length vocab_size."""
        dense = [0.0] * self.vocab_size
        for idx, val in self.encode_sparse(text).items():
            dense[idx] = val
        return dense

    def to_dict(self) -> dict:
        return {
            "min_freq": self.min_freq,
            "max_features": self.max_features,
            "use_char_ngrams": self.use_char_ngrams,
            "vocab": self.vocab,
            "idf": [round(x, 6) for x in self.idf],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "FeatureTokenizer":
        tok = cls(
            min_freq=data.get("min_freq", 1),
            max_features=data.get("max_features", 1600),
            use_char_ngrams=data.get("use_char_ngrams", True),
        )
        tok.vocab = {k: int(v) for k, v in data["vocab"].items()}
        tok.idf = [float(x) for x in data["idf"]]
        return tok
