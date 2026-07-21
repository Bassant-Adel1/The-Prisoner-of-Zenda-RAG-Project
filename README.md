# Prisoner of Zenda — RAG Study Assistant

A retrieval-augmented generation assistant for Anthony Hope's *The Prisoner of Zenda* (Thanaweya Amma
English literature set text). Ask a plot or character question in your own words and get a grounded
answer with the exact chapter(s) cited.

## Pipeline sequence

```
01_documents.py
02_preprocessing.py
03_chunking.py
04_vector_representation.py
05_create_chroma_store.py
06_retrieve_context.py
07_prompting.py
streamlit_app.py
```

## Final retrieval

```
hybrid = 0.4 * BM25 + 0.6 * all-MiniLM-L6-v2 embeddings
```

## Data

`PrisonerOfZenda.txt` — Project Gutenberg eBook #95, 22 chapters, parsed into one document per chapter
with metadata (`chapter_title`, `setting`, `is_current`). Two in-story cover-story/false-lead chapters are
marked `is_current = False` and are corrected later in the plot (see `01_documents.py` for details) —
this lets the context-building step demonstrate filtering outdated information in favor of current,
corrected information.

## Run manually

```bash
python -m pip install -r requirements.txt
cp .env.example .env          # then edit .env and add your real OpenRouter key
python 05_create_chroma_store.py
streamlit run streamlit_app.py
```

## API Key Rules

- Do not commit your real API key inside any Python file.
- Do not commit your real `.env` file (only `.env.example` is tracked).
- Use Streamlit Cloud secrets (TOML) for deployment — see below.

## Streamlit Cloud secrets

In Streamlit Cloud → your app → **Manage app** → **Secrets**, add:

```toml
OPENROUTER_API_KEY = "your_openrouter_key_here"
OPENROUTER_MODEL = "openai/gpt-4o-mini"
```

`streamlit_app.py` reads these automatically when `OPENROUTER_API_KEY` is not already set locally.
