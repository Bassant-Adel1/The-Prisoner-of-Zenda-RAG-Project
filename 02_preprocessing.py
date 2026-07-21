"""
02_preprocessing.py

Step 2 of the RAG pipeline: clean each document's raw text before chunking.

We keep cleaning light on purpose (lowercase + whitespace normalization only).
Aggressive cleaning (stripping punctuation/digits) was tested and did not improve
retrieval on this corpus, while risking damage to character names with apostrophes
(e.g. "Rupert's") -- see the notebook's Section 13 preprocessing comparison.

Run standalone to preview a cleaned document:
    python 02_preprocessing.py
"""

import re
import importlib

documents_module = importlib.import_module("01_documents")


def clean_text(text):
    """Light, safe cleaning: lowercase + collapse whitespace. Keeps punctuation
    and digits intact so character names and chapter references stay searchable."""
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def get_preprocessed_documents():
    """Return the document list from 01_documents.py with an added 'clean_text' field.
    The original 'text' field is preserved (used for display/citation);
    'clean_text' is used downstream for indexing."""
    documents = documents_module.load_documents()
    for doc in documents:
        doc["clean_text"] = clean_text(doc["text"])
    return documents


if __name__ == "__main__":
    docs = get_preprocessed_documents()
    print(f"Preprocessed {len(docs)} documents")
    sample = docs[4]  # Chapter 5 -- the coronation scene
    print("Sample document:", sample["title"], "-", sample["chapter_title"])
    print("Original  :", sample["text"][:150])
    print("Cleaned   :", sample["clean_text"][:150])
