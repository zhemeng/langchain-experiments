# LangChain RAG Experiments

Quick exploration of LangChain for building RAG (Retrieval-Augmented Generation) applications.

## Project: Resume Q&A

Loads a PDF resume, creates embeddings, and answers questions about it using Claude API.

### How to run

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # Add your ANTHROPIC_API_KEY
python rag.py
```

### Tech Stack

- LangChain
- Claude API (Anthropic)
- HuggingFace Embeddings
- FAISS Vector Store

### What I learned

- How to load and chunk PDFs
- Creating embeddings and vector stores
- Building RAG chains with LangChain
- Prompt engineering for context-aware Q&A
