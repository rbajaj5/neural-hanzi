"""Single-slot playback experiment. No other language model calls."""

import json
from collections import Counter
from pathlib import Path

from protocol import digest, dump, sha
from verify_context import ROOT, cases, gate, prompt

BUDGET_MS = 300
SCHEDULES = {"timely": 120, "late": 480, "lost": None, "duplicate": 120}


def decide(policy, key, receipts):
    if policy == "immediate":
        return "play", 0
    for t, token, decision in sorted(receipts):
        if t > BUDGET_MS:
            break
        if policy != "unbound" and token != key:
            continue
        if decision == "support":
            return "play", t
        if policy != "unbound":
            return "abstain", t
    return ("play" if policy == "timer" else "defer"), BUDGET_MS


def replay(path=ROOT / "responses.json"):
    run = json.loads(Path(path).read_text("utf8"))
    for k, name in [("runner", "verify_context.py"), ("design", ROOT / "DESIGN.md")]:
        if run["metadata"][k] != digest(name):
            raise ValueError("Verifier or protocol changed")
    results = {}
    for item, response in zip(cases(), run["responses"], strict=True):
        if (
            not item.items() <= response.items()
            or sha(prompt(item)) != response["prompt_sha256"]
        ):
            raise ValueError("Source changed")
        outcome = gate(item["passage"], response["reply"], response["stop"])
        if outcome != response["decision"]:
            raise ValueError("Gate mismatch")
        results[item["arm"], item["target"]] = outcome
    trials = []
    for (arm, target), outcome in results.items():
        for mode, delay in SCHEDULES.items():
            key = (target, 2)
            events = [] if delay is None else [(delay, key, outcome)]
            if mode == "duplicate":
                events.insert(0, (30, (target, 1), results["supported", target]))
            for policy in ("immediate", "timer", "unbound", "queue"):
                action, t = decide(policy, key, events)
                trials.append(
                    {
                        "arm": arm,
                        "target": target,
                        "mode": mode,
                        "policy": policy,
                        "action": action,
                        "ms": t,
                        "verdict": outcome,
                    }
                )
    counts = {}
    for arm in ("assisted", "primary", "supported", "reversed"):
        counts[arm] = {}
        for p in ("immediate", "timer", "unbound", "queue"):
            rows = [t for t in trials if t["arm"] == arm and t["policy"] == p]
            counts[arm][p] = dict(
                Counter(r["action"] for r in rows),
                mean_ms=sum(r["ms"] for r in rows) / len(rows),
            )
    return {"counts": counts, "trials": trials}


if __name__ == "__main__":
    data = replay()
    dump(ROOT / "replay.json", data)
    print(data["counts"]["assisted"])
