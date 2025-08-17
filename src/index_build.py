# src/index_build.py
from __future__ import annotations
import json, os
from pathlib import Path
from typing import List, Dict
from tqdm import tqdm
import faiss
import numpy as np
from pypdf import PdfReader

from .embeddings_qwen import QwenEmbedder
from .utils import clean_text, sentence_split, chunk_sentences

DATA_DIR = Path("data")
CHUNK_DIR = Path("chunks")
VDB_DIR = Path("vectordb")
CHUNK_DIR.mkdir(parents=True, exist_ok=True)
VDB_DIR.mkdir(parents=True, exist_ok=True)

def _read_file(p: Path) -> str:
    if p.suffix.lower() == ".pdf":
        try:
            reader = PdfReader(str(p))
            pages = [pg.extract_text() or "" for pg in reader.pages]
            return "\n".join(pages)
        except Exception:
            return ""
    elif p.suffix.lower() in {".txt", ".md"}:
        return p.read_text(encoding="utf-8", errors="ignore")
    else:
        return ""

def load_corpus() -> Dict[str, str]:
    corpus = {}
    for p in DATA_DIR.glob("**/*"):
        if p.is_file() and p.suffix.lower() in {".pdf", ".txt", ".md"}:
            txt = _read_file(p)
            if txt:
                corpus[str(p)] = clean_text(txt)
    return corpus

def build_chunks(corpus: Dict[str, str], min_w=100, max_w=300, overlap=30) -> List[Dict]:
    rows = []
    for src, text in corpus.items():
        sents = sentence_split(text)
        chunks = chunk_sentences(sents, min_w, max_w, overlap)
        for i, ch in enumerate(chunks, start=1):
            rows.append({
                "id": f"{src}#S{i}",
                "source": src,
                "chunk_id": i,
                "text": ch
            })
    return rows

def save_chunks(rows: List[Dict], path: Path = CHUNK_DIR / "chunks.jsonl") -> Path:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return path

def load_chunks(path: Path = CHUNK_DIR / "chunks.jsonl") -> List[Dict]:
    rows = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows

def build_faiss(rows: List[Dict], embedder: QwenEmbedder, index_path: Path, meta_path: Path):
    texts = [r["text"] for r in rows]
    if not texts:
        raise RuntimeError("No chunks to index. Put documents into ./data and try again.")
    vecs = embedder.encode(texts, batch_size=32)
    dim = vecs.shape[1]
    index = faiss.IndexFlatIP(dim)  # cosine-sim since vectors are L2-normalized
    index.add(vecs.astype(np.float32))
    faiss.write_index(index, str(index_path))
    # save metadata in the same order as embeddings
    meta = [{"id": rows[i]["id"], "source": rows[i]["source"], "text": rows[i]["text"]} for i in range(len(rows))]
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

def main():
    corpus = load_corpus()
    rows = build_chunks(corpus)
    save_chunks(rows)
    embedder = QwenEmbedder()
    build_faiss(
        rows,
        embedder,
        index_path=VDB_DIR / "index.faiss",
        meta_path=VDB_DIR / "meta.json"
    )
    print(f"Indexed {len(rows)} chunks from {len(corpus)} document(s).")

if __name__ == "__main__":
    main()
