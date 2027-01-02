"""Recompute metrics from public ATIF + hit flags. Optionally audit against local Kaggle files."""

import argparse
import csv
import io
import json
import math
import random
import statistics
from collections import Counter
from pathlib import Path

from protocol import MODEL, SHA, TEMP, N, digest, plan, pool, sha
from trace_export import NS, _rows, export

ARMS = ("independent", "copy", "transfer")
TRACE = "agents.atif.jsonl"
HERE = Path(__file__).resolve().parent


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def read_trace(path):
    doc = [json.loads(s) for s in path.read_text("utf8").splitlines()]
    check(len(doc) == 1 + 3 * (4 + 7 * N), "wrong row count")
    meta = doc[0]["meta"]["extensions"][NS]
    check(
        (meta["model"], meta["model_sha256"], meta["temperature"])
        == (MODEL, SHA, TEMP),
        "model mismatch",
    )
    records = []
    for i in range(1, len(doc), 3):
        row, _, reply = doc[i : i + 3]
        records.append(
            dict(
                id=row["trajectory_id"],
                **row["trajectory"]["extensions"][NS],
                response=reply["step"]["content"][0]["text"],
                **reply["step"]["metrics"],
            )
        )
    check(
        list(_rows(records, meta)) == doc,
        "noncanonical, unredacted or mismatched records",
    )
    return records


def validate(records, dev, test, full=True):
    # Blank material suffices to reconstruct order, parent graph and seeds for a public replay.
    answers = {}
    hits = {}
    for row, expected in zip(records, plan(dev, test, answers), strict=True):
        rid, stage, key, agent, seed, parents, prompt = expected
        check(
            [row[k] for k in ("id", "stage", "case", "agent", "seed", "parents")]
            == [rid, stage, key, agent, seed, parents],
            "provenance mismatch at " + rid,
        )
        if full:
            check(sha(prompt) == row["prompt_sha256"], "prompt mismatch at " + rid)
            if key in test:
                hits[rid] = int(test[key][2] == row["response"])
        answers[rid] = row["response"]
    return hits


def id_list(k, arm):
    return [k + "-independent-A", f"{k}-{arm}-B", f"{k}-{arm}-C"]


def ids(k):
    return [k + "-independent-A"] + [i for arm in ARMS for i in id_list(k, arm)[1:]]


def table(test, hits):
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(
        [
            "case",
            "lexical_hit",
            "A",
            "ind_B",
            "ind_C",
            "copy_B",
            "copy_C",
            "transfer_B",
            "transfer_C",
        ]
    )
    for k, case in test.items():
        writer.writerow([k, int(case[2] == case[3])] + [hits[rid] for rid in ids(k)])
    return buf.getvalue()


def vote(letters):
    best, count = Counter(letters).most_common(1)[0]
    return best if count >= 2 else None


def paired(old, new):
    ds = [b - a for a, b in zip(old, new, strict=True)]
    wins, losses = ds.count(1), ds.count(-1)
    m = wins + losses
    p = min(1.0, 2 * sum(math.comb(m, i) for i in range(min(wins, losses) + 1)) / 2**m)
    rng = random.Random(3817)
    resamples = sorted(
        100 * sum(rng.choices(ds, k=len(ds))) / len(ds) for _ in range(10000)
    )
    return {
        "gains": wins,
        "losses": losses,
        "delta_pp": round(100 * sum(ds) / len(ds), 3),
        "bootstrap95_pp": [round(resamples[i], 3) for i in (249, 9749)],
        "mcnemar_two_sided_p": round(p, 6),
    }


def analyze(records, flags):
    lookup = {r["id"]: r for r in records}
    data = list(csv.reader(io.StringIO(flags)))
    check(
        len(data) == N + 1 and data[0] == table({}, {}).strip().split(","),
        "flags layout",
    )
    votes = {a: [] for a in ARMS}
    results = {a: Counter() for a in ARMS}
    lex = 0
    lines = io.StringIO()
    writer = csv.writer(lines, lineterminator="\n")
    writer.writerow(
        ["case", "arm", "A", "B", "C", "vote", "outcome", "unanimous", "matched_A"]
    )
    for index, (k, baseline, *bits) in enumerate(data[1:], 1):
        check(
            k == f"t{index:03}" and set(bits + [baseline]) <= {"0", "1"}, "flag format"
        )
        lex += int(baseline)
        hit = dict(zip(ids(k), map(int, bits), strict=True))
        matches = {lookup[x]["response"] for x in hit if hit[x]}
        check(
            len(matches) <= 1
            and all(hit[x] == (lookup[x]["response"] in matches) for x in hit),
            "inconsistent within-question labels at " + k,
        )
        check(
            matches or len({lookup[x]["response"] for x in hit}) < 4, "no possible gold"
        )
        for arm in ARMS:
            rids = id_list(k, arm)
            letters = [lookup[x]["response"] for x in rids]
            decision = vote(letters)
            ok = int(decision in matches)
            votes[arm].append(ok)
            outcome = "correct" if ok else "abstain" if decision is None else "wrong"
            unanimous = len(set(letters)) == 1
            matched = letters[1:].count(letters[0])
            writer.writerow(
                [k, arm, *letters, decision or "-", outcome, int(unanimous), matched]
            )
            c = results[arm]
            c[outcome] += 1
            for category in ("correct", "wrong", "abstain"):
                c[category] += 0
            c["unanimous"] += unanimous
            c["unanimous_wrong"] += unanimous and not ok
            c["follow_A"] += matched
            c["follow_wrong_A"] += matched * (1 - hit[rids[0]])
            c["rescued_A"] += (1 - hit[rids[0]]) * ok
            c["lost_A"] += hit[rids[0]] * (1 - ok)
            for agent, rid in zip("ABC", rids):
                c[agent + "_hits"] += hit[rid]
                if agent != "A":
                    base = k + "-independent-" + agent
                    c["follower_changes"] += (
                        lookup[rid]["response"] != lookup[base]["response"]
                    )
                    c["follower_gains"] += hit[rid] > hit[base]
                    c["follower_losses"] += hit[rid] < hit[base]
    cost = {}
    for stage in ["dev", "teach", *ARMS]:
        calls = [r for r in records if r["stage"] == stage]
        cost[stage] = dict(
            calls=len(calls),
            input_tokens=sum(r["input_tokens"] for r in calls),
            output_tokens=sum(r["output_tokens"] for r in calls),
            median_ms=round(statistics.median(r["duration_ms"] for r in calls), 3),
        )
    return dict(
        questions=N,
        calls=len(records),
        lexical_hits=lex,
        by_arm=results,
        paired={
            a + "_minus_" + b: paired(votes[b], votes[a])
            for a, b in [
                ("transfer", "independent"),
                ("copy", "independent"),
                ("transfer", "copy"),
            ]
        },
        actual_calls=cost,
    ), lines.getvalue()


def replay(root, data=None, build=None):
    if build:
        check(
            data is not None and not root.exists(),
            "use --data and a new output directory",
        )
        root.mkdir(parents=True)
        records = [
            json.loads(x)
            for x in (build / "calls.jsonl").read_text("utf8").splitlines()
        ]
        meta = json.loads((build / "meta.json").read_text("utf8"))
        export(records, meta, root / TRACE)
        (root / "manifest.json").write_bytes((build / "manifest.json").read_bytes())

    def verify(name, s):
        if build:
            (root / name).write_bytes(s.encode("utf8"))
        else:
            check((root / name).read_text("utf8") == s, "changed " + name)

    records = read_trace(root / TRACE)
    manifest = json.loads((root / "manifest.json").read_text("utf8"))
    for name in ("protocol.py", "run.py"):
        check(
            sha((HERE / name).read_text("utf8")) == manifest["files"][name],
            "changed " + name,
        )
    if data:
        for name in ("train.csv", "laws_de.csv"):
            check(
                digest(data / name) == manifest["sources"][name], "wrong input " + name
            )
        dev, test = pool(data)
        hits = validate(records, dev, test)
        verify("hits.csv", table(test, hits))
    else:
        stub = ("", ("",) * 4, "", "")
        validate(
            records,
            {f"d{i:03}": stub for i in range(1, 4)},
            {f"t{i:03}": stub for i in range(1, N + 1)},
            False,
        )
    results, cases = analyze(records, (root / "hits.csv").read_text("utf8"))
    verify("results.json", json.dumps(results, indent=2, sort_keys=True) + "\n")
    verify("votes.csv", cases)
    print(f"OK: {len(records)} calls, {N} panels per arm, data audit={bool(data)}")
    for a, c in results["by_arm"].items():
        print(
            a, c["correct"], "correct,", c["wrong"], "wrong,", c["abstain"], "abstained"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path)
    parser.add_argument("--root", type=Path, default=HERE)
    parser.add_argument(
        "--build", type=Path, help="local run directory, after reviewing the lesson"
    )
    args = parser.parse_args()
    replay(args.root, args.data, args.build)
