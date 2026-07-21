"""
06_retrieve_context.py

Step 6 of the RAG pipeline: given a user question, retrieve the best supporting
chunks and turn them into a clean context package for the LLM.

Hybrid retrieval formula (as required by the assignment):
    hybrid_score = 0.4 * BM25_normalized + 0.6 * embedding_similarity (all-MiniLM-L6-v2)

This module reads embeddings from the persisted Chroma store built by
05_create_chroma_store.py -- it does not re-embed the whole corpus per query.
"""

import re
import importlib

import numpy as np

chunking_module = importlib.import_module("03_chunking")
vector_module = importlib.import_module("04_vector_representation")
chroma_module = importlib.import_module("05_create_chroma_store")

BM25_WEIGHT = 0.4
SEMANTIC_WEIGHT = 0.6

# Cached at import time so every query reuses the same chunk list / BM25 index
# instead of rebuilding them on every Streamlit rerun
_chunks = None
_chunks_by_id = None
_bm25_index = None


def _ensure_indexes_built():
    global _chunks, _chunks_by_id, _bm25_index
    if _chunks is None:
        _chunks = chunking_module.get_chunks()
        _chunks_by_id = {c["chunk_id"]: c for c in _chunks}
        _bm25_index = vector_module.build_bm25_index(_chunks)


def min_max_normalize(scores):
    scores = np.array(scores, dtype=float)
    min_score, max_score = scores.min(), scores.max()
    if max_score == min_score:
        return np.zeros_like(scores)
    return (scores - min_score) / (max_score - min_score)


def retrieve_top_k_hybrid(query, k=8):
    """Combine BM25 (lexical) and Chroma/embedding (semantic) scores into one
    ranked list of chunks: hybrid = 0.4 * BM25 + 0.6 * semantic."""
    _ensure_indexes_built()

    # Lexical scores over the full corpus
    bm25_scores = vector_module.bm25_scores_for_query(_bm25_index, query)

    # Semantic scores via Chroma (query the whole collection so we can align
    # its results back onto the same chunk order as the BM25 scores)
    collection = chroma_module.get_collection()
    query_embedding = vector_module.embed_query(query)
    chroma_result = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=len(_chunks),
    )

    # Chroma returns cosine *distance*; convert to a similarity in [0, 1]
    semantic_similarity_by_id = {
        chunk_id: 1 - distance
        for chunk_id, distance in zip(chroma_result["ids"][0], chroma_result["distances"][0])
    }
    semantic_scores = np.array([
        semantic_similarity_by_id.get(c["chunk_id"], 0.0) for c in _chunks
    ])

    combined_scores = (
        BM25_WEIGHT * min_max_normalize(bm25_scores)
        + SEMANTIC_WEIGHT * min_max_normalize(semantic_scores)
    )

    ranking = np.argsort(combined_scores)[::-1][:k]
    results = []
    for idx in ranking:
        row = dict(_chunks[idx])
        row["bm25_score"] = float(bm25_scores[idx])
        row["semantic_score"] = float(semantic_scores[idx])
        row["score"] = float(combined_scores[idx])
        results.append(row)
    return results


def build_context_package(
    query,
    retrieval_k=8,
    max_context_chunks=3,
    max_chunks_per_document=1,
    word_budget=180,
    prefer_current=True,
    min_score_ratio=0.40,
    min_absolute_score=0.05,
):
    """Filter, deduplicate, order, and budget the retrieved chunks into a final
    context string ready to hand to the prompt-building step."""
    candidates = retrieve_top_k_hybrid(query, k=retrieval_k)

    if prefer_current:
        candidates = sorted(
            candidates,
            key=lambda r: (r["is_current"], r["score"], -int(r["narrative_position"])),
            reverse=True,
        )

    max_score = max((r["score"] for r in candidates), default=0.0)
    selected = []
    seen_texts = set()
    per_document_counts = {}
    used_words = 0

    for row in candidates:
        if row["score"] < min_absolute_score:
            continue
        if max_score > 0 and row["score"] < max_score * min_score_ratio:
            continue

        normalized = re.sub(r"\s+", " ", row["chunk_text"]).strip().lower()
        if normalized in seen_texts:
            continue

        doc_count = per_document_counts.get(row["document_id"], 0)
        if doc_count >= max_chunks_per_document:
            continue

        chunk_words = len(row["chunk_text"].split())
        if selected and used_words + chunk_words > word_budget:
            continue

        selected.append(row)
        seen_texts.add(normalized)
        per_document_counts[row["document_id"]] = doc_count + 1
        used_words += chunk_words

        if len(selected) >= max_context_chunks:
            break

    blocks = []
    for position, row in enumerate(selected, start=1):
        currency_label = "CURRENT" if row["is_current"] else "OUTDATED / SUPERSEDED"
        blocks.append(f"[Source {position}] {row['title']} | {currency_label}\n{row['chunk_text']}")

    return {
        "query": query,
        "candidates": candidates,
        "selected": selected,
        "context_text": "\n\n".join(blocks),
        "used_words": used_words,
        "num_sources": len(selected),
    }


if __name__ == "__main__":
    package = build_context_package("Who takes the King's place at the coronation ceremony?")
    print(f"Sources selected: {package['num_sources']}, words used: {package['used_words']}")
    print()
    print(package["context_text"])
