# RAG Chatbot (Qwen3 Embeddings + LLaMA-3.1-8B Q6_K)

A compact Retrieval-Augmented Generation chatbot that runs locally:

- **Embeddings**: Qwen/Qwen3-Embedding-0.6B (Transformers)
- **Vector DB**: FAISS (cosine via inner product on L2-normalized vectors)
- **LLM**: Meta-LLaMA-3.1-8B-Instruct (Q6_K quant) via **Ollama**
- **UI**: Streamlit with **live token streaming**
- **Citations**: shows exact chunks used for answers

## Quickstart

1) **Install system deps**

- Python 3.10+
- [Ollama](https://ollama.com) running locally  
  Pull or create a Q6_K tag for LLaMA-3.1-8B-Instruct, then set an env var:
  ```bash
  export LLM_MODEL="llama3.1-8b-instruct:Q6_K"
