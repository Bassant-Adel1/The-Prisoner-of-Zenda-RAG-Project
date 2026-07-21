"""
03_chunking.py

Step 3 of the RAG pipeline: split each (preprocessed) document into overlapping
word chunks, small enough for precise retrieval but large enough to keep a
coherent thought together.

chunk_size=140, overlap=30 (~110-word stride) keeps each chunk close to one page
of the novel -- tuned up from the lab's chunk_size=38 default because chapters
here run 2,000-2,800 words each, unlike short policy paragraphs.

Run standalone to preview the chunks:
    python 03_chunking.py
"""

import importlib

preprocessing_module = importlib.import_module("02_preprocessing")

CHUNK_SIZE = 140
CHUNK_OVERLAP = 30


def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    words = text.split()
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0:
        raise ValueError("overlap cannot be negative")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start += chunk_size - overlap
    return chunks


def get_chunks():
    """Return a flat list of chunk dicts, each carrying its source document's
    metadata plus the chunk text itself (both raw display text and clean_text
    used for indexing)."""
    documents = preprocessing_module.get_preprocessed_documents()

    chunk_rows = []
    for doc in documents:
        raw_chunks = chunk_text(doc["text"])
        clean_chunks = chunk_text(doc["clean_text"])
        for chunk_index, (raw_chunk, clean_chunk) in enumerate(zip(raw_chunks, clean_chunks)):
            chunk_rows.append({
                "chunk_id": f"doc{doc['document_id']}_chunk{chunk_index}",
                "document_id": doc["document_id"],
                "title": doc["title"],
                "chapter_title": doc["chapter_title"],
                "setting": doc["setting"],
                "doc_type": doc["doc_type"],
                "narrative_position": doc["narrative_position"],
                "is_current": doc["is_current"],
                "chunk_index": chunk_index,
                "chunk_text": raw_chunk,
                "search_text": f"{doc['title']} {doc['chapter_title']} {doc['setting']} {clean_chunk}",
            })
    return chunk_rows


if __name__ == "__main__":
    chunks = get_chunks()
    print(f"Total chunks: {len(chunks)}")
    print("Sample chunk:")
    print(chunks[0]["chunk_id"], "-", chunks[0]["title"])
    print(chunks[0]["chunk_text"][:200])
