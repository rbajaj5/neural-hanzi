"""Normalize local, visible-text exports of the two official constitutions."""

import csv
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"
URL = {
    "DE": "https://www.gesetze-im-internet.de/gg/BJNR000010949.html",
    "NL": "https://puc.overheid.nl/mp-bundels/doc/PUC_33051_10/20230222/",
}


def parse(text):
    paragraphs = {}
    key = None
    for s in text.splitlines():
        s = " ".join(s.split())
        if not s:
            continue
        heading = re.fullmatch(r"(?:Art\.?|Artikel)\s+(\d+[a-z]?)", s)
        if heading:
            key = heading[1]
            if key in paragraphs:
                raise ValueError(f"Repeated heading {key}")
            paragraphs[key] = []
            continue
        if key is None:
            raise ValueError("Expected an article heading before the first paragraph")
        s = re.sub(r"^(?:\(\d+\)|(?:\* )?\d+\.)(?: |$)", "", s)
        if s:
            paragraphs[key].append(s)
    return {k: " ".join(p) for k, p in paragraphs.items()}


def verify(documents):
    with (ROOT / "documents.csv").open(encoding="utf8") as f:
        expected = {
            (r["country"], r["article"]): r["sha256"]
            for r in csv.DictReader(f)
            if r["country"] in documents
        }
    actual = {
        (c, k): hashlib.sha256(s.encode()).hexdigest()
        for c, docs in documents.items()
        for k, s in docs.items()
    }
    bad = sorted(
        k for k in actual.keys() | expected.keys() if actual.get(k) != expected.get(k)
    )
    if bad:
        raise ValueError(
            f"Source mismatch, check snapshot, headings, paragraph labels and navigation: {bad}"
        )


if __name__ == "__main__":
    documents = {
        c: parse((BUILD / f"{c}.txt").read_text(encoding="utf-8-sig")) for c in URL
    }
    verify(documents)
    (BUILD / "articles.json").write_text(
        json.dumps(documents, ensure_ascii=False), encoding="utf8"
    )
    print("Article hashes matched:", {c: len(arts) for c, arts in documents.items()})
