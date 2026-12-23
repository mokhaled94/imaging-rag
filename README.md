# Imaging RAG

[![CI](https://github.com/mokhaled94/imaging-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/mokhaled94/imaging-rag/actions/workflows/ci.yml)

Ask questions about medical imaging documents and get answers with citations that open the exact passage. Embedding, search and reranking run locally on CPU. Only the final answer needs an LLM key.

```mermaid
flowchart LR
    F[PDF, TXT, MD] --> C[Sentence-aware chunks]
    C --> V[(Chroma vectors)]
    C --> B[BM25 index]
    Q[Question] --> V & B
    V & B --> R[Rank fusion]
    R --> X[Cross-encoder reranker]
    X --> L[LLM]
    L --> K[Citation check]
    K --> A[Answer with sources]
```

## Results

Known-item retrieval over 316 PubMed abstracts (717 chunks). Each paper's title is held out of the index and used as the query, and the only correct result is the abstract it came from.

| Method | Recall@1 | Recall@5 | MRR@10 | Time per query |
|---|---|---|---|---|
| Dense (MiniLM) | 0.820 | 0.972 | 0.885 | 21 ms |
| BM25 | 0.829 | 0.953 | 0.884 | 2 ms |
| Hybrid | 0.854 | 0.981 | 0.910 | 22 ms |
| **Hybrid + reranker** | **0.905** | **0.984** | **0.938** | 621 ms |

Timings are from a 2-core CPU. Reranking gives the best first result, but costs about 600 ms. Titles are easier queries than real questions, so use these numbers to compare methods, not to predict accuracy in use.

Reproduce with the commands under [Evaluate](#evaluate). PubMed's ranking changes over time, so expect small differences.

## Run it

```bash
cp .env.example .env    # add an LLM key
docker compose up --build
```

Open http://localhost:8501 for the app or http://localhost:8000/docs for the API. The first search downloads two small models.

Without Docker:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[ui,dev]"
python scripts/fetch_corpus.py            # about 300 PubMed abstracts
python scripts/index_folder.py data/corpus
set -a; source .env; set +a
uvicorn imaging_rag.api:app &
streamlit run ui.py
```

| Endpoint | Purpose |
|---|---|
| `POST /documents` | Upload and index a file |
| `GET /documents` | List sources and chunk counts |
| `POST /search` | Retrieval only, no LLM key needed |
| `POST /chat` | Answer with checked citations |

## Evaluate

```bash
python scripts/fetch_corpus.py
python evals/retrieval.py                  # writes evals/results.json
python evals/faithfulness.py questions.jsonl   # LLM as judge, needs a key
```

## Design notes

- **Chunks are 220 tokens.** The embedding model silently ignores everything past 256 tokens, so the common 500 to 1,000 token chunks would lose half their text.
- **Fusion uses ranks, not scores.** Cosine similarity and BM25 have no shared scale.
- **Citations are checked in code.** Numbers that match no retrieved passage are removed and reported in `invalid_citations`. This proves the passage exists, not that it supports the claim, which is what `faithfulness.py` measures.
- **Chroma is the source of truth.** BM25 is rebuilt from it in memory. That is simple and fast for thousands of chunks. For millions, use a search engine with built-in hybrid search.

## Limits

- Scanned PDFs need OCR first.
- There is no login. Keep it on localhost or put it behind an authenticating proxy.
- Questions and retrieved passages go to the LLM provider, so do not index patient data.

MIT licensed. The PubMed abstracts belong to their publishers and are not included.
