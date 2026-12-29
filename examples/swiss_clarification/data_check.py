"""Inspect the competition archive locally. Write only aggregate provenance."""

import argparse
import csv
import hashlib
import io
import json
import re
import unicodedata
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def normalize(q):
    return re.sub(r"[^\w]+", " ", unicodedata.normalize("NFKC", q).casefold()).strip()


def load(path):
    splits = {}
    with zipfile.ZipFile(path) as archive:
        for split in ["train", "val"]:
            with archive.open(split + ".csv") as f:
                rows = list(
                    csv.DictReader(
                        io.TextIOWrapper(f, encoding="utf-8-sig", newline="")
                    )
                )
            assert set(rows[0]) == {"query_id", "query", "gold_citations"}
            splits[split] = [
                (
                    r["query_id"],
                    r["query"].strip(),
                    frozenset(
                        x.strip() for x in r["gold_citations"].split(";") if x.strip()
                    ),
                )
                for r in rows
            ]
    return splits


def fingerprint(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def audit(path):
    data = load(path)
    stats = {}
    for key, rows in data.items():
        stats[key] = {
            "rows": len(rows),
            "missing": sum(not (i and q and g) for i, q, g in rows),
            "distinct_ids": len({i for i, q, g in rows}),
            "distinct_normalized_questions": len({normalize(q) for _, q, _ in rows}),
            "unique_citations": len(set().union(*(g for _, _, g in rows))),
            "gold_items": sum(len(g) for _, _, g in rows),
        }
    stats["exact_split_overlap"] = len(
        set.intersection(
            *({normalize(q) for _, q, g in rows} for rows in data.values())
        )
    )
    print(stats, flush=True)
    assert not any(r["missing"] for r in [stats["train"], stats["val"]])
    with zipfile.ZipFile(path) as archive:
        stats["sha256"] = {
            key: hashlib.sha256(archive.read(key + ".csv")).hexdigest() for key in data
        }
        stats["archive_sha256"] = fingerprint(path)
        with archive.open("test.csv") as f:
            stats["test_rows_not_scored"] = sum(
                1
                for _ in csv.DictReader(
                    io.TextIOWrapper(f, encoding="utf-8-sig", newline="")
                )
            )
        target = set().union(*(g for rows in data.values() for _, q, g in rows))
        valid = set()
        csv.field_size_limit(16000000)
        for file in ["laws_de.csv", "court_considerations.csv"]:
            n = 0
            with archive.open(file) as f:
                reader = csv.reader(
                    io.TextIOWrapper(f, encoding="utf-8-sig", newline="")
                )
                pos = next(reader).index("citation")
                for row in reader:
                    if row:
                        n += 1
                        if row[pos] in target:
                            valid.add(row[pos])
            stats[file] = {"rows": n, "crc32": f"{archive.getinfo(file).CRC:08x}"}
            print(file, n, len(valid), flush=True)
    for k, rows in data.items():
        stats[k]["gold_items_outside_corpus"] = sum(len(g - valid) for _, q, g in rows)
    # Private cache: only relevant IDs, no corpus texts, not for distribution.
    build = ROOT / "build"
    build.mkdir(exist_ok=True)
    (build / "valid.json").write_text(json.dumps(sorted(valid)), encoding="utf8")
    stats["cache_sha256"] = fingerprint(build / "valid.json")
    (ROOT / "data_audit.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    audit(p.parse_args().archive)
