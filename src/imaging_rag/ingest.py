"""Turn files into overlapping chunks that remember where they came from."""

import hashlib
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

SUPPORTED = {".pdf", ".txt", ".md"}
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    source: str
    page: int


def read_pages(path: Path) -> list[tuple[int, str]]:
    """Return (page number, text). Plain text files count as a single page."""
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED:
        raise ValueError(f"Unsupported file type: {suffix or 'none'}")
    if suffix == ".pdf":
        pages = [(n, p.extract_text() or "") for n, p in enumerate(PdfReader(path).pages, 1)]
    else:
        pages = [(1, path.read_text(encoding="utf-8", errors="replace"))]
    if not any(text.strip() for _, text in pages):
        raise ValueError("No extractable text. A scanned PDF needs OCR first.")
    return pages


def split_text(text: str, size: int, overlap: int, count: Callable[[str], int]) -> list[str]:
    """Pack whole sentences into chunks of at most `size` tokens.

    Neighbouring chunks share up to `overlap` tokens. A sentence longer than `size`
    is cut on word boundaries.
    """
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")

    units: list[tuple[str, int]] = []
    for sentence in _SENTENCE.split(" ".join(text.split())):
        if not sentence:
            continue
        n = count(sentence)
        if n <= size:
            units.append((sentence, n))
            continue
        part: list[str] = []
        for word in sentence.split(" "):
            if part and count(" ".join([*part, word])) > size:
                units.append((" ".join(part), count(" ".join(part))))
                part = []
            part.append(word)
        units.append((" ".join(part), count(" ".join(part))))

    chunks: list[str] = []
    current: list[tuple[str, int]] = []
    for unit in units:
        if current and sum(n for _, n in current) + unit[1] > size:
            chunks.append(" ".join(t for t, _ in current))
            tail: list[tuple[str, int]] = []
            for prev in reversed(current):
                kept = sum(n for _, n in tail) + prev[1]
                if kept > overlap or kept + unit[1] > size:
                    break
                tail.insert(0, prev)
            current = tail
        current.append(unit)
    if current:
        chunks.append(" ".join(t for t, _ in current))
    return chunks


def chunk_file(
    path: Path, size: int, overlap: int, count: Callable[[str], int], source: str | None = None
) -> list[Chunk]:
    source = source or path.name
    chunks = []
    for page, text in read_pages(path):
        for i, body in enumerate(split_text(text, size, overlap, count)):
            digest = hashlib.sha256(f"{source}|{page}|{i}|{body}".encode()).hexdigest()[:16]
            chunks.append(Chunk(digest, body, source, page))
    return chunks
