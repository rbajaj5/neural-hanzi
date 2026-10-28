"""Retrieve paper passages locally; never upload the RAG or its contents.

Requires the existing aate RAG environment. Only use an index you trust:
its chunks.pkl is a Python pickle, not a safe interchange format.
"""
import argparse
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

QUERIES = [
    "Simplex compositional distributed assurance",
    "delayed observations shield controllability",
    "household temporal constraints manipulation",
    "autonomous vehicle intersection reservations delay safety fallback",
]


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--rag-root", type=Path, required=True)
    parser.add_argument("--query", action="append")
    args = parser.parse_args()
    root = args.rag_root.resolve()
    sys.path.insert(0, str(root))
    from aate.hybrid_retriever import HybridPaperRetriever, HybridRetrievalConfig

    with (root / ".aate_index" / "chunks.pkl").open("rb") as stream:
        chunks = pickle.load(stream)
    retriever = HybridPaperRetriever(
        SimpleNamespace(chunks=chunks), corpus_dir=root / "papers",
        cfg=HybridRetrievalConfig(reranker_model=None),
    )
    print(f"Local keyword retrieval: {len(chunks)} chunks; no vector search or LLM calls.")
    for query in args.query or QUERIES:
        scores = retriever._keyword_scores(query, None)
        candidates = sorted(chunks, key=lambda c: scores.get(c.chunk_id, 0), reverse=True)
        seen = set()
        print(f"\nQUERY: {query}")
        for chunk in candidates:
            if not chunk.filename.lower().endswith(".pdf") or chunk.filename in seen:
                continue
            if scores.get(chunk.chunk_id, 0) <= 0:
                continue
            seen.add(chunk.filename)
            print(f"{chunk.filename} | page {chunk.page} | chunk {chunk.chunk_id}")
            print(chunk.text[:3500])
            if len(seen) == 3:
                break


if __name__ == "__main__":
    main()
