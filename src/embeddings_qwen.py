# src/embeddings_qwen.py
from __future__ import annotations
from typing import List
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel

class QwenEmbedder:
    """
    Minimal wrapper around Qwen3-Embedding-0.6B.
    Uses mean pooling on last hidden state and L2-normalizes vectors
    for cosine-sim via inner product in FAISS.
    """
    def __init__(self, model_name: str = "Qwen/Qwen3-Embedding-0.6B", device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(model_name, trust_remote_code=True)
        self.model.to(self.device).eval()

    @torch.no_grad()
    def encode(self, texts: List[str], batch_size: int = 16, max_length: int = 512) -> np.ndarray:
        out_vecs = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            tok = self.tokenizer(
                batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
            ).to(self.device)
            out = self.model(**tok)
            last_hidden = out.last_hidden_state  # [B, T, H]
            mask = tok["attention_mask"].unsqueeze(-1).expand_as(last_hidden).float()
            summed = (last_hidden * mask).sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1e-9)
            mean_pooled = summed / counts
            vec = mean_pooled.cpu().numpy()
            # L2 normalize
            vec = vec / (np.linalg.norm(vec, axis=1, keepdims=True) + 1e-12)
            out_vecs.append(vec)
        return np.vstack(out_vecs)
