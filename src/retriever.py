# src/retriever.py
from __future__ import annotations
import json
from pathlib import Path
from typing import List, Dict, Tuple
import faiss
import numpy as np
from .embeddings_qwen import QwenEmbedder

VDB_DIR = Path("vectordb")

class Retriever:
    def __init__(self, top_k: int = 4, device: str | None = None):
        self.top_k = top_k
        self.index = faiss.read_index(str(VDB_DIR / "index.faiss"))
        with (VDB_DIR / "meta.json").open("r", encoding="utf-8") as f:
            self.meta = json.load(f)
        self.embedder = QwenEmbedder(device=device)

    def search(self, query: str) -> List[Dict]:
        qvec = self.embedder.encode([query]).astype(np.float32)
        D, I = self.index.search(qvec, self.top_k)
        hits = []
        for rank, (idx, score) in enumerate(zip(I[0], D[0]), start=1):
            m = self.meta[idx]
            hits.append({
                "rank": rank,
                "score": float(score),
                "id": m["id"],
                "source": m["source"],
                "text": m["text"]
            })
        return hits
