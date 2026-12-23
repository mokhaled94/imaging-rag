"""Index every supported file in a folder into the persistent store the API uses."""

import argparse
from pathlib import Path

from imaging_rag.api import get_index
from imaging_rag.config import get_settings
from imaging_rag.ingest import SUPPORTED, chunk_file


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    folder = ap.parse_args().folder
    s, index, chunks = get_settings(), get_index(), []
    for path in sorted(p for p in folder.rglob("*") if p.suffix.lower() in SUPPORTED):
        try:
            source = path.relative_to(folder).as_posix()
            chunks += chunk_file(
                path, s.chunk_tokens, s.chunk_overlap, index.embedder.count_tokens, source
            )
        except Exception as exc:
            print(f"skipped {path}: {exc}")
    index.add(chunks)
    print(f"{len(index.sources())} documents, {len(index.chunks)} chunks")


if __name__ == "__main__":
    main()
