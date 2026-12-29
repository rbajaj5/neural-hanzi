"""Closed vocabulary, synthetic queue replay. Run with Python 3.12."""

import csv
import json
from pathlib import Path
from unicodedata import normalize

ROOT = Path(__file__).resolve().parent
# Restricted senses for this exercise, not exhaustive dictionary definitions.
WORDS = [
    ("vi-Latn", "Vietnamese", "nước", "water", "country"),
    ("vi-Hani", "Vietnamese / chữ Nôm", "渃", "water", "country"),
    ("ug-Arab", "Uyghur", "سۇ", "water", "river"),
    ("mn-Cyrl", "Mongolian", "ус", "water"),
    ("mn-Mong", "Mongolian", "ᠤᠰᠤ", "water"),
    ("mnc-Mong", "Manchu", "ᠮᡠᡴᡝ", "water"),
    ("mn-Cyrl", "Mongolian", "мөрөн", "river"),
    ("mn-Mong", "Mongolian", "ᠮᠥᠷᠡᠨ", "river"),
]
INDEX = {(tag, word): senses for tag, _, word, *senses in WORDS}
TASK = "water"


def verify(tag, token, claim, receipt, active):
    if receipt != active:
        return "stale"
    senses = INDEX.get((tag, normalize("NFC", token)))
    if not senses:
        return "unknown"
    if claim is None and len(senses) > 1:
        return "clarify"
    if claim is not None and claim not in senses:
        return "inconsistent"
    return "accept" if (claim or senses[0]) == TASK else "wrong_resource"


def run():
    rows = []
    splits = 0
    whole = 0
    fragments = 0
    for i, (tag, language, w, *senses) in enumerate(WORDS):
        data = json.dumps({"language": tag, "word": w}, ensure_ascii=False).encode(
            "utf-8"
        )
        assert json.loads(data)["word"] == w
        raw = w.encode("utf-8")
        # Arrival reordering: assemble by fragment offset, not arrival order.
        for j in range(1, len(raw)):
            chunks = [(j, raw[j:]), (0, raw[:j])]
            joined = b"".join(v for _, v in sorted(chunks)).decode("utf-8")
            naive = "".join(v.decode("utf-8", "replace") for _, v in sorted(chunks))
            splits += 1
            whole += joined == w
            fragments += naive == w
        sense = senses[0]
        active = (i, 2, "D01")
        valid = "accept" if sense == TASK else "wrong_resource"
        variants = [
            ("confirmed", w, sense, active, valid),
            ("missing_sense", w, None, active, "clarify" if len(senses) > 1 else valid),
            ("delayed_receipt", w, sense, (i, 1, "D01"), "stale"),
            ("wrong_owner", w, sense, (i, 2, "D03"), "stale"),
            ("truncated_word", w[:-1], sense, active, "unknown"),
            ("contradiction", w, "pad", active, "inconsistent"),
        ]
        if len(senses) > 1:
            variants.append(("other_sense", w, senses[1], active, "wrong_resource"))
        if normalize("NFD", w) != w:
            variants.append(("decomposed", normalize("NFD", w), sense, active, valid))
        for case, token, claim, receipt, expected in variants:
            result = verify(tag, token, claim, receipt, active)
            assert result == expected, (case, token, expected, result)
            # Identical vocabulary but ignores claim, version, and agent.
            naive = INDEX.get((tag, normalize("NFC", token)), [None])[0] == TASK
            sense_only = verify(tag, token, claim, active, active)
            rows.append(
                [
                    tag,
                    case,
                    token,
                    claim or "",
                    *receipt,
                    sense_only,
                    naive,
                    expected,
                    result,
                ]
            )
    assert whole == splits
    with (ROOT / "cases.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "language",
                "case",
                "token",
                "sense",
                "task",
                "version",
                "agent",
                "sense_only",
                "first_gloss_accept",
                "expected",
                "verified",
            ]
        )
        writer.writerows(rows)
    report = {
        "entries": WORDS,
        "tests": len(rows),
        "expected_accept": sum(r[-2] == "accept" for r in rows),
        "first_gloss_false_accept": sum(r[-2] != "accept" and r[-3] for r in rows),
        "sense_only_false_accept": sum(
            r[-2] != "accept" and r[-4] == "accept" for r in rows
        ),
        "checked_false_accept": sum(
            r[-2] != "accept" and r[-1] == "accept" for r in rows
        ),
        "ambiguous_without_sense": sum(r[-1] == "clarify" for r in rows),
        "byte_splits": splits,
        "split_decode_correct": fragments,
        "reassembled_correct": whole,
    }
    assert all(
        r[-3] and r[-4] == "accept" and r[-1] == "accept"
        for r in rows
        if r[-2] == "accept"
    )
    (ROOT / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print({k: v for k, v in report.items() if k != "entries"})


if __name__ == "__main__":
    run()
