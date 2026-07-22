# Libraries Used — Prisoner of Zenda RAG Project

## External libraries (in `requirements.txt`)

| Library | Used in | What it does in this project |
|---|---|---|
| `streamlit` | `streamlit_app.py` | Builds the web UI (text input, buttons, sidebar, source expanders) |
| `chromadb` | `05_create_chroma_store.py`, `06_retrieve_context.py` | Persistent vector database — stores chunk embeddings on disk and runs semantic similarity search |
| `sentence-transformers` | `04_vector_representation.py` | Loads the `all-MiniLM-L6-v2` model and turns text into embedding vectors |
| `rank-bm25` | `04_vector_representation.py`, `06_retrieve_context.py` | BM25Okapi — lexical (keyword) retrieval, the 0.4 side of the hybrid score |
| `scikit-learn` | (installed dependency; not directly imported) | Included for compatibility with `sentence-transformers` / general ML utilities |
| `numpy` | `06_retrieve_context.py` | Array math: normalizing scores, combining BM25 + semantic scores, ranking |
| `python-dotenv` | `07_prompting.py` | Loads `OPENROUTER_API_KEY` / `OPENROUTER_MODEL` from the local `.env` file |
| `openai` | `07_prompting.py` | OpenAI-compatible client used to call OpenRouter's API (`gpt-4o-mini`) |

## Python standard library (built-in, no install needed)

| Module | Used in | What it does |
|---|---|---|
| `re` | `01_documents.py`, `02_preprocessing.py`, `03_chunking.py`, `06_retrieve_context.py` | Regex: splitting chapters, cleaning text, deduplicating chunks |
| `os` | `01_documents.py`, `05_create_chroma_store.py`, `07_prompting.py` | File paths, reading environment variables |
| `importlib` | `02_preprocessing.py` through `streamlit_app.py` | Imports the numbered modules (`01_documents.py`, etc.) since their names start with a digit and can't be imported with a plain `import` statement |

## Install everything at once

```bash
python -m pip install -r requirements.txt
```
