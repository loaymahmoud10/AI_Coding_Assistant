# AI Coding Assistant

An internship project for a Streamlit-based AI coding assistant. The project
uses Groq through LangChain, HuggingFace embeddings, and ChromaDB as its only
persistent store.

## Current milestone

Milestone 1 is complete: project configuration, Pydantic models, reusable
helpers, and a runnable Streamlit shell are in place. LLM, retrieval, memory,
feedback learning, and code execution modules are intentionally not yet
implemented.

## Prerequisites

- Python 3.13
- A Groq API key before beginning LLM-powered milestones

## Run

1. Create and activate a Python 3.13 virtual environment.
2. Install dependencies with `pip install -r requirements.txt`.
3. Copy `.env.example` to `.env`, then add `GROQ_API_KEY` when required.
4. Start the UI with `streamlit run app.py`.

## Architecture rules

- `app.py` contains Streamlit UI only.
- Business logic belongs in `src/services`.
- Chroma access belongs exclusively in `src/storage/chroma_manager.py`.
- Embeddings belong exclusively in `src/services/embeddings_service.py`.
- LLM access belongs exclusively in `src/services/llm_service.py`.
