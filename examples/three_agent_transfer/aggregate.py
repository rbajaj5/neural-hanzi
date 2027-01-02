"""Verify the supplemental ATIF document and score Kemeny winners without guessing tails."""

import argparse
import csv
import io
import json
from collections import Counter
from pathlib import Path

from kemeny import kemeny
from protocol import OPTIONS, N, pool, sha
from rank import requests
from score import ARMS, TRACE, check, id_list, ids, read_trace, vote
from trace_export import NS, _rows, export


def aggregate(root, data=None, build=None):
    calls = read_trace(root / TRACE)
    source = {r["id"]: r for r in calls}
    path = root / "rankings.atif.jsonl"
    meta = json.loads((root / TRACE).read_text("utf8").splitlines()[0])["meta"][
        "extensions"
    ][NS]
    if build:
        check(data and not path.exists(), "use --data and a fresh folder")
        rows = [
            json.loads(x)
            for x in (build / "tails.jsonl").read_text("utf8").splitlines()
        ]
        export(rows, meta, path, source)
        (root / "ranking.json").write_bytes((build / "ranking.json").read_bytes())
    info = json.loads((root / "ranking.json").read_text("utf8"))
    check(
        info["script"] == sha(Path(__file__).with_name("rank.py").read_text("utf8")),
        "script drift",
    )
    check(info["llama_version"][0] == meta["runtime"], "mismatched runtime")
    doc = [json.loads(s) for s in path.read_text("utf8").splitlines()]
    rows = []
    for i in range(1, len(doc), 3):
        r, _, step = doc[i : i + 3]
        rows.append(
            dict(
                id=r["trajectory_id"],
                **r["trajectory"]["extensions"][NS],
                response=step["step"]["content"][0]["text"],
                **step["step"]["metrics"],
            )
        )
    check(doc == list(_rows(rows, meta, source)), "unexpected ranking record")
    cases = (
        pool(data)[1]
        if data
        else {f"t{i:03}": ("", ("",) * 4, "", "") for i in range(1, N + 1)}
    )
    full = {}
    for rec, (r, prompt, _) in zip(rows, requests(calls, cases), strict=True):
        rid = r["id"]
        check(
            rec["id"] == rid + "-tail"
            and rec["parents"] == [rid] + r["parents"]
            and rec["seed"] == r["seed"] + 20000
            and rec["case"] == r["case"]
            and rec["agent"] == r["agent"]
            and rec["stage"] == "rank",
            "rank lineage",
        )
        if data:
            check(rec["prompt_sha256"] == sha(prompt), "wrong ranking prompt")
        full[rid] = r["response"] + rec["response"]
        check(sorted(full[rid]) == list(OPTIONS), "bad order")
    report = io.StringIO()
    out = csv.writer(report, lineterminator="\n")
    out.writerow(
        ["case", "arm", "A", "B", "C", "method", "cost", "orders", "winners", "outcome"]
    )
    counters = {a: Counter() for a in ARMS}
    flags = list(csv.reader((root / "hits.csv").read_text("utf8").splitlines()))[1:]
    for k, _, *hits in flags:
        good = {
            source[i]["response"] for i, h in zip(ids(k), hits, strict=True) if int(h)
        }
        for arm in ARMS:
            group = id_list(k, arm)
            first = [source[i]["response"] for i in group]
            majority = vote(first)
            if group[0] in full:
                orders = [full[i] for i in group]
                result = kemeny(orders)
                how = "subset-DP"
                winner = result["winners"]
                if majority:
                    check(winner == majority, "majority violated")
                cost, count = result["cost"], result["orders"]
            else:
                check(len(set(first)) == 1, "missing ballots")
                orders, winner = first, majority
                how, cost, count = "unanimous-first", "", ""
            if len(winner) == 1 and winner not in first:
                raise ValueError(
                    "A new winning letter needs an additional verified hit flag"
                )
            outcome = (
                "tie" if len(winner) > 1 else "correct" if winner in good else "wrong"
            )
            if data and outcome != "tie":
                check(
                    (winner == cases[k][2]) == (outcome == "correct"), "winner mismatch"
                )
            out.writerow([k, arm, *orders, how, cost, count, winner, outcome])
            c = counters[arm]
            c[how] += 1
            c[outcome] += 1
            c["multiple_optimal_orders"] += bool(count and count > 1)
            c["winner_changed"] += winner != majority
    counts = (
        json.dumps(dict(calls=len(rows), summary=counters), indent=2, sort_keys=True)
        + "\n"
    )
    for name, s in [("kemeny.csv", report.getvalue()), ("kemeny.json", counts)]:
        if build:
            (root / name).write_bytes(s.encode("utf8"))
        check((root / name).read_text("utf8") == s, "changed " + name)
    print(counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--data", type=Path)
    p.add_argument("--build", type=Path)
    a = p.parse_args()
    aggregate(a.root, a.data, a.build)
