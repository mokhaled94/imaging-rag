"""Known-item retrieval benchmark: can a paper be found from its title?

Titles are held out of the index and used as queries. The one relevant document is the
abstract the title came from. This needs no hand labelling and no LLM.
"""

import argparse
import json
import time
from pathlib import Path

from imaging_rag.config import get_settings
from imaging_rag.index import HybridIndex
from imaging_rag.ingest import Chunk, split_text
from imaging_rag.models import LocalEmbedder, LocalReranker


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", type=Path, default=Path("data/corpus"))
    ap.add_argument("--out", type=Path, default=Path("evals/results.json"))
    args = ap.parse_args()

    s = get_settings()
    embedder = LocalEmbedder(s.embedding_model)
    index = HybridIndex(
        embedder, LocalReranker(s.reranker_model), candidates=s.candidates, rerank_top=s.rerank_top
    )
    queries, chunks = {}, []
    for path in sorted(args.corpus.glob("*.txt")):
        title, abstract = path.read_text("utf-8").split("\n\n", 1)
        queries[path.stem] = title
        parts = split_text(abstract, s.chunk_tokens, s.chunk_overlap, embedder.count_tokens)
        chunks += [Chunk(f"{path.stem}-{i}", t, path.stem, 1) for i, t in enumerate(parts)]
    if not queries:
        raise SystemExit("No corpus found. Run scripts/fetch_corpus.py first.")
    index.add(chunks)

    results = {}
    for mode in ("dense", "bm25", "hybrid", "rerank"):
        ranks, start = [], time.perf_counter()
        for doc, title in queries.items():
            # Several chunks can come from one paper, so rank distinct papers.
            hits = index.search(title, k=20, mode=mode)
            papers = list(dict.fromkeys(h.chunk.source for h in hits))
            ranks.append(papers.index(doc) + 1 if doc in papers[:10] else None)
        n = len(ranks)
        results[mode] = {
            "recall@1": round(sum(r == 1 for r in ranks) / n, 3),
            "recall@5": round(sum(r is not None and r <= 5 for r in ranks) / n, 3),
            "mrr@10": round(sum(1 / r for r in ranks if r) / n, 3),
            "ms_per_query": round((time.perf_counter() - start) / n * 1000, 1),
        }
        print(mode, results[mode])
    report = {"documents": len(queries), "chunks": len(chunks), "results": results}
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
