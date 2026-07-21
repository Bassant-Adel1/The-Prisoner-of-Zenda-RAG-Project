"""
05_create_chroma_store.py

Step 5 of the RAG pipeline: build the persistent Chroma vector store.

Run this once (or whenever the source text / chunking settings change):
    python 05_create_chroma_store.py

It will:
  1. Rebuild all chunks from 01-03.
  2. Embed every chunk with all-MiniLM-L6-v2 (04_vector_representation.py).
  3. Store the embeddings + text + metadata in ./chroma_db (persisted to disk).

06_retrieve_context.py reads from this store at query time -- it does NOT
re-embed the whole corpus on every query.
"""

import importlib
import os

import chromadb

chunking_module = importlib.import_module("03_chunking")
vector_module = importlib.import_module("04_vector_representation")

CHROMA_PATH = os.path.join(os.path.dirname(__file__), "chroma_db")
COLLECTION_NAME = "zenda_chunks"


def create_chroma_store():
    chunks = chunking_module.get_chunks()
    print(f"Embedding {len(chunks)} chunks with {vector_module.EMBEDDING_MODEL_NAME}...")
    embeddings = vector_module.build_chunk_embeddings(chunks)

    client = chromadb.PersistentClient(path=CHROMA_PATH)

    # Recreate the collection from scratch so re-running this script never
    # duplicates or leaves stale chunks behind
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    collection.add(
        ids=[c["chunk_id"] for c in chunks],
        embeddings=embeddings.tolist(),
        documents=[c["chunk_text"] for c in chunks],
        metadatas=[
            {
                "document_id": c["document_id"],
                "title": c["title"],
                "chapter_title": c["chapter_title"],
                "setting": c["setting"],
                "doc_type": c["doc_type"],
                "narrative_position": c["narrative_position"],
                "is_current": c["is_current"],
                "chunk_index": c["chunk_index"],
            }
            for c in chunks
        ],
    )

    print(f"Chroma store built at '{CHROMA_PATH}' with {collection.count()} chunks.")
    return collection


def get_collection():
    """Open the existing persisted collection (used by 06_retrieve_context.py).
    Raises if create_chroma_store() has not been run yet."""
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    return client.get_collection(COLLECTION_NAME)


if __name__ == "__main__":
    create_chroma_store()
