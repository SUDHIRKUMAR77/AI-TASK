# src/utils.py
from __future__ import annotations
import re
from typing import List, Iterable, Tuple

def clean_text(text: str) -> str:
    text = re.sub(r'\s+', ' ', text)  # collapse whitespace
    text = re.sub(r'\u00A0', ' ', text)  # nbsp
    return text.strip()

def word_count(text: str) -> int:
    return len(text.split())

def sentence_split(text: str) -> List[str]:
    # lightweight sentence splitter (no NLTK download hiccups)
    # splits on ., !, ? while keeping abbreviations roughly intact
    parts = re.split(r'(?<=[.!?])\s+(?=[A-Z"(\[])', text)
    return [p.strip() for p in parts if p.strip()]

def chunk_sentences(
    sentences: List[str],
    min_words: int = 100,
    max_words: int = 300,
    overlap_words: int = 30
) -> List[str]:
    chunks, buf, count = [], [], 0
    for sent in sentences:
        w = word_count(sent)
        # hard cap: very long sentences split mid-way by words
        if w > max_words:
            words = sent.split()
            for i in range(0, len(words), max_words):
                slice_ = " ".join(words[i:i+max_words])
                if slice_:
                    chunks.append(slice_)
            continue
        if count + w <= max_words:
            buf.append(sent)
            count += w
        else:
            if count >= min_words:
                chunks.append(" ".join(buf))
                # overlap
                if overlap_words > 0:
                    tail = " ".join(" ".join(buf).split()[-overlap_words:])
                    buf = [tail] if tail else []
                    count = word_count(" ".join(buf))
                else:
                    buf, count = [], 0
                buf.append(sent)
                count += w
            else:
                # if below min, just flush anyway to avoid huge buffer
                buf.append(sent)
                chunks.append(" ".join(buf))
                buf, count = [], 0
    if buf:
        chunks.append(" ".join(buf))
    return [c.strip() for c in chunks if word_count(c) >= 20]
