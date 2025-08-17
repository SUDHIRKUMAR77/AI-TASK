# src/prompt.py
from __future__ import annotations
from typing import List, Dict

SYSTEM_PROMPT = (
    "You are a careful assistant. Answer only from the provided context. "
    "If the answer is not in the context, say you don't know. "
    "At the end, list citations like [S1], [S2] for the chunks you used."
)

def build_messages(query: str, contexts: List[Dict]) -> list[dict]:
    # stitch numbered sources for easy inline citations
    ctx_lines = []
    for i, c in enumerate(contexts, start=1):
        ctx_lines.append(f"[S{i}] {c['text']}")
    context_block = "\n\n".join(ctx_lines)
    user_block = (
        f"Context:\n{context_block}\n\n"
        f"User question: {query}\n\n"
        "Rules: Use only the Context. Cite sources like [S1], [S2] at the end."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_block}
    ]
