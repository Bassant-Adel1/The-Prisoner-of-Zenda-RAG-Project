"""
04_vector_representation.py

Step 4 of the RAG pipeline: turn chunk text into the two representations the
hybrid retriever needs:
  1. A BM25 index (lexical / keyword matching)
  2. Dense embeddings from all-MiniLM-L6-v2 (semantic matching), used later to
     populate the Chroma vector store in 05_create_chroma_store.py

Run standalone to sanity-check both representations on one query:
    python 04_vector_representation.py
"""

import re
import importlib

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

chunking_module = importlib.import_module("03_chunking")

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

_embedding_model = None


def get_embedding_model():
    """Lazily load the SentenceTransformer model (downloads on first use)."""
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _embedding_model


def simple_tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def build_bm25_index(chunks):
    tokenized_chunks = [simple_tokenize(c["search_text"]) for c in chunks]
    return BM25Okapi(tokenized_chunks)


def build_chunk_embeddings(chunks):
    """Encode every chunk's search_text into a normalized embedding vector."""
    model = get_embedding_model()
    texts = [c["search_text"] for c in chunks]
    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    return embeddings


def embed_query(query):
    model = get_embedding_model()
    return model.encode([query], convert_to_numpy=True, normalize_embeddings=True)[0]


def bm25_scores_for_query(bm25_index, query):
    return np.array(bm25_index.get_scores(simple_tokenize(query)))


if __name__ == "__main__":
    chunks = chunking_module.get_chunks()
    bm25_index = build_bm25_index(chunks)

    sample_query = "Who takes the King's place at the coronation ceremony?"
    scores = bm25_scores_for_query(bm25_index, sample_query)
    top_idx = np.argsort(scores)[::-1][:3]
    print("Top BM25 matches for:", sample_query)
    for i in top_idx:
        print(" -", chunks[i]["title"], "| score:", round(scores[i], 3))

    print()
    print("Loading embedding model (requires internet on first run)...")
    try:
        vec = embed_query(sample_query)
        print("Query embedding shape:", vec.shape)
    except Exception as e:
        print("Could not load embedding model:", e)
