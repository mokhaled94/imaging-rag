"""Download PubMed abstracts on imaging topics as text files, using NCBI E-utilities.

Abstracts stay on your machine: they belong to their publishers and are not in this repo.
"""

import argparse
import time
from pathlib import Path

import httpx
from defusedxml import ElementTree

BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
TOPICS = [
    "DICOM interoperability",
    "PACS workflow radiology",
    "deep learning vessel segmentation CT angiography",
    "coronary centerline extraction",
    "medical image de-identification",
    "CT radiation dose reduction reconstruction",
    "MRI artifact reduction",
    "radiology report generation language model",
]


def get(http: httpx.Client, path: str, params: dict) -> httpx.Response:
    """GET with backoff. NCBI allows about three requests a second without a key."""
    for attempt in range(6):
        time.sleep(0.4)
        response = http.get(path, params=params)
        if response.status_code != 429:
            return response.raise_for_status()
        time.sleep(2**attempt)
    raise SystemExit("NCBI is still rate limiting this address. Try again in a few minutes.")


def parse(xml: str) -> list[tuple[str, str, str]]:
    rows = []
    for article in ElementTree.fromstring(xml).iter("PubmedArticle"):
        pmid = article.findtext("./MedlineCitation/PMID")
        title = article.find(".//ArticleTitle")
        parts = ["".join(a.itertext()).strip() for a in article.findall(".//Abstract/AbstractText")]
        abstract = "\n".join(p for p in parts if p)
        if pmid and title is not None and len(abstract) > 300:
            rows.append((pmid, "".join(title.itertext()).strip(), abstract))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("data/corpus"))
    ap.add_argument("--per-topic", type=int, default=40)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    seen: set[str] = set()
    with httpx.Client(base_url=BASE, timeout=60) as http:
        for topic in TOPICS:
            query = f"{topic} AND hasabstract AND english[lang] AND 2015:2025[pdat]"
            found = get(
                http,
                "/esearch.fcgi",
                params={
                    "db": "pubmed",
                    "term": query,
                    "retmax": args.per_topic,
                    "retmode": "json",
                    "sort": "relevance",
                },
            )
            ids = [i for i in found.json()["esearchresult"]["idlist"] if i not in seen]
            if not ids:
                continue
            xml = get(
                http, "/efetch.fcgi", params={"db": "pubmed", "id": ",".join(ids), "retmode": "xml"}
            )
            for pmid, title, abstract in parse(xml.text):
                seen.add(pmid)
                (args.out / f"PMID{pmid}.txt").write_text(f"{title}\n\n{abstract}\n", "utf-8")
    print(f"{len(seen)} abstracts in {args.out}")


if __name__ == "__main__":
    main()
