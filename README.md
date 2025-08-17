 # 📚 RAG Chatbot – Document-Grounded Question Answering

This project implements a **Retrieval-Augmented Generation (RAG) chatbot** as part of the **Junior AI Engineer Assignment**.  
It answers user queries based on provided documents (PDF/TXT/MD) using **semantic search** and an **instruction-tuned LLM**, with real-time streaming responses in a **Streamlit interface**.

---

## 🚀 Features
- **Document Preprocessing & Chunking**: Sentence-aware splitting into 100–300 word segments with overlap.
- **Embeddings**: Generated using **Qwen3-Embedding-0.6B**.
- **Vector Database**: FAISS index for fast semantic search.
- **Retriever**: Retrieves top-k relevant chunks per query.
- **LLM Integration**: Meta-LLaMA-3.1-8B-Instruct (Q6_K) via **Ollama**.
- **Prompting**: Injects retrieved chunks with user query, enforces grounded factual answers + citations.
- **Streamlit UI**:
  - Real-time token streaming
  - Context expander showing retrieved chunks
  - Sidebar with model info, rebuild/reset options
  - File upload for new documents

---

## 📂 Project Structure
```markdown
# 🤖 RAG Chatbot: Document Q&A with Ollama, FAISS, and Streamlit

An end-to-end RAG (Retrieval-Augmented Generation) chatbot for querying custom documents. This project uses **Ollama** for the LLM, **FAISS** for an efficient vector database, and **Streamlit** for a user-friendly web interface.

---

## 📂 Project Structure

```

AI\_TASK/
│
├── chunks/                    \# JSONL file with processed chunks
│   └── chunks.jsonl
│
├── data/                      \# Input documents (PDF/TXT/MD)
│   ├── AI\_Training\_Document.pdf
│   └── AI Training Document.pdf
│
├── src/                       \# Core modules
│   ├── embeddings\_qwen.py     \# Embedding model wrapper
│   ├── index\_build.py         \# Document preprocessing + index building
│   ├── llm\_ollama.py          \# Ollama LLM integration (streaming)
│   ├── prompt.py              \# Prompt template + formatting
│   ├── retriever.py           \# FAISS retriever
│   └── utils.py               \# Text cleaning, chunking utils
│
├── vectordb/                  \# Vector DB files
│   ├── index.faiss
│   └── meta.json
│
├── app.py                     \# Streamlit chatbot app
├── requirements.txt           \# Python dependencies
└── README.md                  \# Project documentation

````

---

## ⚙️ Installation & Setup

1.  **Clone Repository**

    ```bash
    git clone [https://github.com/SUDHIRKUMAR77/RAG_Chatbot-.git](https://github.com/SUDHIRKUMAR77/RAG_Chatbot-.git)
    cd RAG_Chatbot-
    ```

2.  **Create Virtual Environment**

    ```bash
    python -m venv .venv
    # Activate
    .venv\Scripts\activate     # Windows
    source .venv/bin/activate  # Linux/Mac
    ```

3.  **Install Dependencies**

    ```bash
    pip install -r requirements.txt
    ```

4.  **Setup Ollama + Model**

    * **Install Ollama:** Follow the official instructions to install Ollama for your operating system.
    * **Pull the required model:** Open your terminal and run the following command to download the specified model.

        ```bash
        ollama pull llama3.1-8b-instruct:Q6_K
        ```

    * **Verify with:**

        ```bash
        ollama list
        ```

    * (Optional) **Set environment variable:** This is useful for specifying the model if you don't use the default.

        ```bash
        set LLM_MODEL=llama3.1-8b-instruct:Q6_K    # Windows
        export LLM_MODEL=llama3.1-8b-instruct:Q6_K # Linux/Mac
        ```

---

## ▶️ Running the App

1.  **Build the Index**

    Place your PDF, TXT, or MD documents inside the `/data` folder, then run the following command to process them and build the vector database.

    ```bash
    python -m src.index_build
    ```

    This generates the following files:

    * `/chunks/chunks.jsonl`
    * `/vectordb/index.faiss`
    * `/vectordb/meta.json`

2.  **Start Streamlit App**

    ```bash
    streamlit run app.py
    ```

    Open your web browser and navigate to: 📍 `http://localhost:8501`

---

## 💡 Usage

* Ask queries in the chat input box.
* Responses will stream token-by-token.
* Click on the **"Context"** expander to view the source chunks retrieved from the documents, along with their similarity scores.
* Use the sidebar options to upload new documents, rebuild the index, or clear the chat history.

**📝 Example Queries**

* “What is mentioned in Section 5 of the document?”
* “Does this document include arbitration rules?”
* “What is the governing law?”

---

## 📊 Deliverables

* An **end-to-end RAG pipeline** combining a retriever and a generator.
* A **Streamlit chatbot** with real-time streaming responses.
* A **vector database** built and stored with **FAISS**.
* Functionality for answering questions based on custom documents, complete with **citations**.
* A comprehensive `README.md` and a reproducible folder structure.

---

## 📌 Notes

* **Ollama Service:** Ensure the Ollama service is running in the background (`ollama serve`). If you encounter API errors (e.g., 404), double-check that the service is active.
* **Performance:** The embedding process runs faster on a GPU but is also fully functional on a CPU.

---

## 🖼️ Demo

👉 Screenshots and a video demo are available in the repository.


---

### Author
👤 Sudhir Kumar
🔗 [GitHub Repo](https://github.com/SUDHIRKUMAR77/RAG_Chatbot-)
````