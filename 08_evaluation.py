"""
08_evaluation.py

Step 8 (evaluation) of the RAG pipeline: measure retrieval quality and answer
quality against a hand-labeled ground truth set.

Reads ground_truth.csv (columns: query, relevant_document_ids, reference_answer)
and reports, for the hybrid retriever (06_retrieve_context.py):
    - Precision@3
    - Recall@3
    - Hit Rate@3
    - MRR (Mean Reciprocal Rank)

And, for the full generation pipeline (retrieval + 07_prompting.py):
    - Semantic Similarity between each generated answer and its reference answer
      (cosine similarity of all-MiniLM-L6-v2 embeddings -- the same model used
      for retrieval, so no extra model download is needed)

Run standalone:
    python 08_evaluation.py

Requires the Chroma store to already exist (run 05_create_chroma_store.py first)
and, for the semantic-similarity metric, an OPENROUTER_API_KEY in .env -- without
a key the script still reports the four retrieval metrics and skips generation.
"""

import csv
import importlib

import numpy as np

retrieve_module = importlib.import_module("06_retrieve_context")
vector_module = importlib.import_module("04_vector_representation")
rag = importlib.import_module("07_prompting")

GROUND_TRUTH_PATH = "ground_truth.csv"
RESULTS_PATH = "evaluation_results.csv"
K = 3


def load_ground_truth(path=GROUND_TRUTH_PATH):
    """Read ground_truth.csv into a list of dicts:
    {"query": str, "relevant_document_ids": [int, ...], "reference_answer": str}

    relevant_document_ids in the CSV are 1-based CHAPTER numbers (semicolon
    separated for multi-chapter answers, e.g. "4;5"), converted here to the
    pipeline's own 0-based document_id (chapter_number - 1)."""
    rows = []
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            chapter_numbers = [int(x) for x in row["relevant_document_ids"].split(";")]
            rows.append({
                "query": row["query"],
                "relevant_document_ids": [n - 1 for n in chapter_numbers],
                "reference_answer": row["reference_answer"],
            })
    return rows


# --- Retrieval metrics (same definitions used throughout the project) ------

def precision_at_k(retrieved_ids, relevant_ids, k):
    hits = set(retrieved_ids[:k]).intersection(set(relevant_ids))
    return len(hits) / k


def recall_at_k(retrieved_ids, relevant_ids, k):
    hits = set(retrieved_ids[:k]).intersection(set(relevant_ids))
    return len(hits) / len(relevant_ids)


def hit_rate_at_k(retrieved_ids, relevant_ids, k):
    return int(len(set(retrieved_ids[:k]).intersection(set(relevant_ids))) > 0)


def reciprocal_rank(retrieved_ids, relevant_ids):
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in set(relevant_ids):
            return 1 / rank
    return 0.0


# --- Answer-quality metric --------------------------------------------------

def semantic_similarity(text_a, text_b):
    """Cosine similarity between the embeddings of two texts, using the same
    all-MiniLM-L6-v2 model already used for retrieval (04_vector_representation.py).
    1.0 = identical meaning, 0.0 = unrelated."""
    vec_a = vector_module.embed_query(text_a)
    vec_b = vector_module.embed_query(text_b)
    return float(np.dot(vec_a, vec_b) / (np.linalg.norm(vec_a) * np.linalg.norm(vec_b)))


# --- Evaluation loop ---------------------------------------------------------

def evaluate(ground_truth, k=K, generate_answers=True):
    results = []
    for item in ground_truth:
        query = item["query"]
        relevant_ids = item["relevant_document_ids"]

        retrieved = retrieve_module.retrieve_top_k_hybrid(query, k=k)
        retrieved_ids = [r["document_id"] for r in retrieved]

        row = {
            "query": query,
            "relevant_document_ids": relevant_ids,
            "retrieved_document_ids": retrieved_ids,
            f"precision@{k}": precision_at_k(retrieved_ids, relevant_ids, k),
            f"recall@{k}": recall_at_k(retrieved_ids, relevant_ids, k),
            f"hit_rate@{k}": hit_rate_at_k(retrieved_ids, relevant_ids, k),
            "reciprocal_rank": reciprocal_rank(retrieved_ids, relevant_ids),
        }

        if generate_answers:
            try:
                context_package = retrieve_module.build_context_package(
                    query, retrieval_k=8, max_context_chunks=k
                )
                generated_answer = rag.generate_answer(query, context_package["context_text"])
                row["generated_answer"] = generated_answer
                row["semantic_similarity"] = semantic_similarity(generated_answer, item["reference_answer"])
            except Exception as e:
                row["generated_answer"] = f"[generation failed: {e}]"
                row["semantic_similarity"] = None

        results.append(row)
        print(f"  done: {query[:60]}...")

    return results


def summarize(results, k=K):
    n = len(results)
    summary = {
        f"precision@{k}": sum(r[f"precision@{k}"] for r in results) / n,
        f"recall@{k}": sum(r[f"recall@{k}"] for r in results) / n,
        f"hit_rate@{k}": sum(r[f"hit_rate@{k}"] for r in results) / n,
        "mrr": sum(r["reciprocal_rank"] for r in results) / n,
    }
    similarity_scores = [r["semantic_similarity"] for r in results if r.get("semantic_similarity") is not None]
    if similarity_scores:
        summary["avg_semantic_similarity"] = sum(similarity_scores) / len(similarity_scores)
    return summary


def save_results_csv(results, path=RESULTS_PATH):
    fieldnames = list(results[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow(row)


if __name__ == "__main__":
    ground_truth = load_ground_truth()
    print(f"Loaded {len(ground_truth)} ground-truth queries from {GROUND_TRUTH_PATH}")

    generate_answers = bool(rag.OPENROUTER_API_KEY)
    if not generate_answers:
        print("No OPENROUTER_API_KEY set -- skipping generation, reporting retrieval metrics only.")
    print()

    results = evaluate(ground_truth, k=K, generate_answers=generate_answers)

    summary = summarize(results, k=K)
    print()
    print(f"=== Evaluation Summary (hybrid retrieval, k={K}) ===")
    for metric, value in summary.items():
        print(f"{metric}: {value:.3f}")

    save_results_csv(results)
    print()
    print(f"Full per-query results saved to {RESULTS_PATH}")
