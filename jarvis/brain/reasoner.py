"""Independent local reasoning, summarization, comparison, and Q&A engine.

Pure Python — zero external LLM APIs. Implements:
    - Extractive summarization (TF-IDF + sentence centrality / TextRank-style)
    - Side-by-side topic/document comparison (shared vs. distinctive terms)
    - Grounded Q&A over arbitrary text snippets & memory items
    - Context-aware follow-up pronoun resolution ("read it", "summarize that")
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import List, Tuple

_SENT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD_RE = re.compile(r"[a-z0-9]+")
_STOP = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "as", "into", "and", "or", "but", "if", "then",
    "this", "that", "these", "those", "it", "its", "they", "them", "their",
    "we", "our", "you", "your", "i", "my", "me", "not", "no", "can", "will",
    "just", "so", "also", "very", "more", "than", "about", "which", "who",
}


def split_sentences(text: str) -> List[str]:
    parts = [s.strip() for s in _SENT_RE.split(text.strip()) if s.strip()]
    return [p for p in parts if len(p) >= 20] or parts


def _keywords(text: str) -> List[str]:
    return [w for w in _WORD_RE.findall(text.lower()) if len(w) > 2 and w not in _STOP]


def summarize_text(text: str, max_sentences: int = 4) -> str:
    """Extractive TextRank/TF-IDF centrality summarizer in pure Python."""
    sentences = split_sentences(text)
    if len(sentences) <= max_sentences:
        return " ".join(sentences)

    sent_kw = [_keywords(s) for s in sentences]
    df: Counter[str] = Counter()
    for kw in sent_kw:
        df.update(set(kw))
    n = len(sentences)

    # Build TF-IDF vector for each sentence
    vecs = []
    for kw in sent_kw:
        tf = Counter(kw)
        v = {}
        norm_sq = 0.0
        for w, c in tf.items():
            idf = math.log((1.0 + n) / (1.0 + df[w])) + 1.0
            val = (1.0 + math.log(c)) * idf
            v[w] = val
            norm_sq += val * val
        norm = math.sqrt(norm_sq) or 1.0
        vecs.append({w: val / norm for w, val in v.items()})

    # Centrality score = sum of cosine similarity with every other sentence + small lead bias
    scores: List[Tuple[int, float]] = []
    for i in range(n):
        vi = vecs[i]
        centrality = 0.0
        for j in range(n):
            if i == j:
                continue
            vj = vecs[j]
            centrality += sum(vi[w] * vj.get(w, 0.0) for w in vi)
        lead_bias = 0.15 if i == 0 else 0.0
        scores.append((i, centrality + lead_bias))

    top_idx = sorted([i for i, _ in sorted(scores, key=lambda x: x[1], reverse=True)[:max_sentences]])
    return " ".join(sentences[i] for i in top_idx)


def compare_texts(label_a: str, text_a: str, label_b: str, text_b: str) -> str:
    """Compare two topics/articles/products using pure-Python lexical overlap & key points."""
    ka = Counter(_keywords(text_a))
    kb = Counter(_keywords(text_b))
    shared = sorted((set(ka.keys()) & set(kb.keys())), key=lambda w: ka[w] + kb[w], reverse=True)[:8]
    only_a = [w for w, _ in ka.most_common(20) if w not in kb][:6]
    only_b = [w for w, _ in kb.most_common(20) if w not in ka][:6]

    sum_a = summarize_text(text_a, max_sentences=2)
    sum_b = summarize_text(text_b, max_sentences=2)
    overlap = len(set(ka) & set(kb)) / max(1, len(set(ka) | set(kb)))

    lines = [
        f"Comparison: {label_a} vs {label_b} (overlap: {overlap * 100:.0f}%)",
        f"• {label_a}: {sum_a or '(no summary)'}",
        f"• {label_b}: {sum_b or '(no summary)'}",
    ]
    if shared:
        lines.append(f"• Shared themes: {', '.join(shared)}")
    if only_a:
        lines.append(f"• Distinct to {label_a}: {', '.join(only_a)}")
    if only_b:
        lines.append(f"• Distinct to {label_b}: {', '.join(only_b)}")
    return "\n".join(lines)


def answer_question(question: str, context_text: str, top_k: int = 3) -> str:
    """Return the most relevant grounded sentences from local context for a question."""
    q_kw = set(_keywords(question))
    if not q_kw:
        return summarize_text(context_text, max_sentences=2)
    sentences = split_sentences(context_text)
    scored: List[Tuple[float, str]] = []
    for s in sentences:
        s_kw = _keywords(s)
        if not s_kw:
            continue
        overlap = sum(1 for w in s_kw if w in q_kw)
        if overlap > 0:
            score = overlap / math.sqrt(len(s_kw))
            scored.append((score, s))
    scored.sort(key=lambda x: x[0], reverse=True)
    if not scored:
        return "I couldn't find an exact answer in the provided local context."
    return " ".join(s for _, s in scored[:top_k])


def resolve_followup(text: str, last_file: str | None = None, last_url: str | None = None) -> str:
    """Expand lightweight pronoun references ('it', 'that file', 'that page') using context."""
    low = text.lower().strip()
    if last_file and re.search(r"\b(that file|this file|the last file|read it|summarize it)\b", low):
        if "read" in low or "summarize" in low:
            return re.sub(r"\b(that file|this file|the last file|it)\b", last_file, text, flags=re.IGNORECASE)
    if last_url and re.search(r"\b(that website|that page|this page|that link)\b", low):
        return re.sub(r"\b(that website|that page|this page|that link)\b", last_url, text, flags=re.IGNORECASE)
    return text
