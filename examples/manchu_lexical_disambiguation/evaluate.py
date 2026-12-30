"""Align the response-only code sheets, preserving the original grouping."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from freeze import main as check_freeze
from protocol import digest, dump
from review import records, worksheet


def load(root, ratings):
    key = json.loads(Path("scoring/key.json").read_text("utf8"))
    joined = {}
    stamps = json.loads((ratings / "bound.json").read_text("utf8"))
    for arm in ["primary", "assisted"]:
        folder = root / arm
        if (folder / "review.jsonl").read_text("utf8") != worksheet(root, arm):
            raise ValueError("Worksheet mismatch")
        if stamps[arm] != digest(folder / "review.jsonl"):
            raise ValueError("New responses require a fresh evaluation; see README")
        with (ratings / (arm + ".tsv")).open(encoding="utf8", newline="") as f:
            reviews = list(csv.DictReader(f, delimiter="\t"))
        for n, (ans, r) in enumerate(zip(records(root, arm), reviews, strict=True), 1):
            k = key[ans["id"]]
            if int(r["number"]) != n or (k["condition"] == "E9") != (arm == "assisted"):
                raise ValueError("Alignment error")
            for col, codes in [
                ("pos", "NVPOU"),
                ("morph", "NVPOU"),
                ("lex", "RWOU"),
                ("sense", "BJGOU"),
            ]:
                if len(r[col]) != 1 or r[col] not in codes:
                    raise ValueError(r)
            if set(r["flags"]) - set("HAQS"):
                raise ValueError(r)
            visible = k["condition"] != "E6"
            metadata = {**k, **r}
            del metadata["sense"]
            joined[k["label"]] = dict(
                **metadata,
                id=ans["id"],
                arm=arm,
                expected=k["sense"],
                observed=r["sense"],
                match=int(k["sense"] == r["sense"]) if k["sense"] else None,
                pos_ok=int(k["category"] == r["pos"]) if visible else None,
                morph_ok=int(k["category"] == r["morph"]) if visible else None,
                family=int(r["lex"] == "R") if visible else None,
                tokens=len(ans["target_ids"]),
                standalone=len(ans["standalone_ids"]),
                chars=ans["target_chars"],
                passage_tokens=ans["passage_tokens"],
                prompt_tokens=ans["prompt_tokens"],
                generated=ans["output_tokens"],
                truncated=ans["truncated"],
            )
    if len(joined) != len(key):
        raise ValueError("Missing labels")
    return joined


def matrix(rows, predictions):
    out = {s: dict.fromkeys("BJGOU", 0) for s in "BJ"}
    for row, pred in zip(rows, predictions, strict=True):
        out[row["expected"]][pred] += 1
    return {
        "correct": sum(out[s][s] for s in "BJ"),
        "n": len(rows),
        "predictions": predictions,
        "confusion": out,
    }


def counts(rows):
    return {
        k: [sum(v), len(v)]
        for k in ("family", "pos_ok", "morph_ok", "match")
        for v in [[r[k] for r in rows if r[k] is not None]]
    }


def compare(pairs):
    results = {"pairs": [[x["label"], y["label"]] for x, y in pairs]}
    for k in ["observed", "pos", "reading"]:
        results[k + "_same"] = sum(x[k] == y[k] for x, y in pairs)
    for k in ["family", "match", "pos_ok", "morph_ok"]:
        deltas = [y[k] - x[k] for x, y in pairs if None not in (x[k], y[k])]
        results[k] = {
            "n": len(deltas),
            "gains": deltas.count(1),
            "losses": deltas.count(-1),
            "delta": sum(deltas),
        }
    return results


def summarize(by):
    names = ["sutra", "code", "silver"]
    anchors = [by[x] for x in names]
    allrows = list(by.values())
    sets = {
        t: [by[k + t] for k in names] for t in ("", "_gap", "_swap", "_reverse", "_aid")
    }
    preds = {
        ("blind" if not t else t[1:]): [r["observed"] for r in rows]
        for t, rows in sets.items()
    }
    preds["majority"] = [
        Counter(r["expected"] for r in anchors).most_common(1)[0][0]
    ] * len(names)
    preds["lookup"] = ["G"] * len(names)
    preds["morphology"] = ["J" if r["category"] == "P" else "U" for r in anchors]
    preds["isolated"] = [
        by[x]["observed"] for x in ["joligan", "joolibure", "jooligan"]
    ]
    comparisons = {
        c: [(by[r["parent"]], r) for r in allrows if r["condition"] == c]
        for c in ("E4", "E5", "E6", "E7", "E9")
    }
    comparisons.update({k[1:]: list(zip(anchors, v)) for k, v in sets.items() if k})
    comparisons["fixed_single_o"] = [(by["sutra"], by["silver_swap"])]
    comparisons["fixed_double_o"] = [(by["sutra_swap"], by["silver"])]
    comparisons["cue_change"] = [
        (by["Fucihi_" + t], by["Menggun_" + t]) for t in ["joligan", "jooligan"]
    ]
    comparisons["context_growth"] = [(by["sutra_sentence"], by["sutra"])]
    result = {
        "anchors": names,
        "groups": {k or "blind": counts(v) for k, v in sets.items()},
        "sense": {k: matrix(anchors, v) for k, v in preds.items()},
        "paired": {k: compare(v) for k, v in comparisons.items()},
        "flags": {},
        "conditions": {},
    }
    for arm in ["primary", "assisted"]:
        rr = [r for r in allrows if r["arm"] == arm]
        flags = {f: sum(f in r["flags"] for r in rr) for f in "HAQS"}
        result["flags"][arm] = dict(
            n=len(rr), **flags, truncated=sum(r["truncated"] for r in rr)
        )
    for condition in sorted({r["condition"] for r in allrows}):
        rr = [r for r in allrows if r["condition"] == condition]
        result["conditions"][condition] = {"n": len(rr), "descriptive_only": counts(rr)}
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("runs"))
    ap.add_argument("--ratings", type=Path, default=Path("scoring"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    a = ap.parse_args()
    check_freeze(True)
    rows = load(a.root, a.ratings)
    a.out.mkdir(exist_ok=True)
    summary = summarize(rows)
    dump(a.out / "summary.json", summary)
    with (a.out / "items.csv").open("w", encoding="utf8", newline="") as fp:
        writer = csv.DictWriter(
            fp, fieldnames=list(next(iter(rows.values()))), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(
            sorted(rows.values(), key=lambda x: (x["condition"], x["label"]))
        )
    print(summary["groups"], summary["flags"])


if __name__ == "__main__":
    main()
