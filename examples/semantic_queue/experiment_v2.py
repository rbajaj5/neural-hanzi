"""Replay the original matched schedules with text perturbations and independent source."""

import csv
import json
from collections import Counter
from itertools import product

import numpy as np
import torch

from cases import FORMS, ROOT, base, pairs
from verify import Message, action, cached, compare, meaning, norm

GATES = ("none", "exact", "qwen", "roles", "session")
STRESS = ("clean", "paraphrase", "short", "lost_not", "mixed", "common_fault")


def load():
    with (ROOT / "qwen.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    for a, b in zip(rows, pairs(), strict=True):
        assert all(a[k] == str(v) for k, v in b.items())
        a.update(b)
    return rows


def score(rows, device):
    def tensor(x):
        return torch.tensor(x, device=device)

    for r in rows:
        for k in ("source", "received"):
            r[k + "_slots"] = meaning(r["tag"], r[k])
        r["bound_slots"] = meaning(r["tag"], r["received"], single=True)
        r["action"] = action(r["bound_slots"])
    a, b = (tensor([r[k + "_slots"] for r in rows]) for k in ("source", "received"))
    votes = tensor([[float(r[k]) for k in ("forward", "reverse")] for r in rows])
    gates = {
        "exact": tensor([int(norm(r["source"]) == norm(r["received"])) for r in rows]),
        "qwen": (votes >= 0.5).all(1).long(),
        "roles": compare(a, b),
        "session": compare(a, tensor([r["bound_slots"] for r in rows])),
    }
    for key, values in gates.items():
        for r, v in zip(rows, values.tolist(), strict=True):
            r[key] = v


def report(rows):
    out = []
    for field, group in [("kind", "all")] + [
        (k, v) for k in ("kind", "tag") for v in sorted({r[k] for r in rows})
    ]:
        part = [r for r in rows if group == "all" or r[field] == group]
        for gate in GATES[1:]:
            counts = Counter((r["equivalent"], r[gate]) for r in part)
            out.append(
                {
                    "group": group,
                    "gate": gate,
                    "n": len(part),
                    "valid_pass": counts[1, 1],
                    "valid_block": counts[1, 0],
                    "valid_review": counts[1, -1],
                    "changed_pass": counts[0, 1],
                    "changed_block": counts[0, 0],
                    "changed_review": counts[0, -1],
                }
            )
    return out


def cache_audit(rows):
    total = 0
    result = {}
    for bound in (False, True):
        cache = {}
        total = passed = 0
        for i, r in enumerate(rows):
            if r["kind"] != "drop_negation":
                continue

            def check(m):
                a, b = (meaning(m.tag, s) for s in (m.source, m.received))
                return compare(torch.tensor(a), torch.tensor(b)).item() == 1

            order = (i, 2, r["tag"], r["source"])
            assert cached(cache, Message(*order, r["source"]), check, bound)
            passed += int(cached(cache, Message(*order, r["received"]), check, bound))
            total += 1
        result["payload_key" if bound else "version_key"] = passed
    return {"changed": total, "stale_passes": result}


def message(book, tag, j, stress):
    cancel = j in (2, 3)
    if stress == "short" and j < 4:
        return book[tag, j, "implicit_me"]
    if cancel and stress == "common_fault":
        # The authoritative register also lost the negation; score the new
        # request against itself. The physical task truth remains a cancellation.
        return book[tag, j - 2, "intact"]
    if cancel and stress in ("lost_not", "mixed"):
        return book[tag, j, "drop_negation"]
    return book[tag, j, "rephrase" if stress in ("paraphrase", "mixed") else "intact"]


def replay(rows, device):
    book = {(r["tag"], r["source_id"], r["kind"]): r for r in rows}
    data = base.tape()
    t = torch.tensor(data, device=device)
    initial = base.parse(device)[:, :6]
    out = []
    for stress, gate in product(STRESS, GATES):

        def choice(r, gate=gate):
            return r["action"] if gate == "none" or r[gate] == 1 else -1

        lookup = torch.tensor(
            [
                [choice(message(book, f["id"], j, stress)) for j in range(6)]
                for f in FORMS
            ],
            device=device,
        )
        if gate == "none" and stress == "clean":
            assert torch.equal(lookup, initial)
        result = base.simulation(t, lookup).cpu().numpy()
        # Re-run every decision and actuation tick on CPU with the same tape.
        np.testing.assert_array_equal(
            result, base.simulation(t.cpu(), lookup.cpu()).numpy()
        )
        for pi, policy in enumerate(base.POLICIES):
            for fi, f in enumerate(FORMS):
                for ci, ch in enumerate(base.CHANNELS):
                    sample = result[pi, fi, ci]
                    scores = base.measure(data[ci], sample)
                    assert (
                        scores["correct"] + scores["wrong_drink"] + scores["unserved"]
                        == scores["live"]
                    )
                    no_pour = int(((sample[:, 0] == 0) & (data[ci, :, -1] == 0)).sum())
                    unresolved = int((sample[:, 0] < 0).sum())
                    out.append(
                        dict(
                            stress=stress,
                            gate=gate,
                            policy=policy,
                            tag=f["id"],
                            channel=ch,
                            **scores,
                            cancel_confirmed=no_pour,
                            unresolved=unresolved,
                        )
                    )
    return out


def main():
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for recorded run")
    rows = load()
    score(rows, "cuda")
    reference = load()
    score(reference, "cpu")
    assert rows == reference
    stats = report(rows)
    replayed = replay(rows, "cuda")
    base.save_csv(ROOT / "scores.csv", stats)
    base.save_csv(ROOT / "decisions.csv", rows)
    base.save_csv(ROOT / "replay.csv", replayed)
    run = {
        "gpu": torch.cuda.get_device_name(),
        "device": "cuda",
        "seed": base.SEED,
        "schedules_per_channel": base.N,
        "channels": base.CHANNELS,
        "cpu_agreement": True,
        "pairs": len(rows),
        "forms": len(FORMS),
        "languages": len({r["language"] for r in rows}),
        "cache": cache_audit(rows),
        "torch": torch.__version__,
        "numpy": np.__version__,
    }
    (ROOT / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    print(run)
    for s in stats:
        if s["group"] in (
            "all",
            "drop_negation",
            "implicit_me",
            "rephrase",
            "reverse_clauses",
        ):
            print(*s.values())
    for r in replayed:
        if (
            r["policy"] == "confirmed"
            and r["stress"] == "mixed"
            and r["channel"] == "jitter"
            and (r["tag"] == "vi-Latn" or r["gate"] == "qwen")
        ):
            print(
                *(
                    r[k]
                    for k in (
                        "gate",
                        "tag",
                        "correct",
                        "wrong_drink",
                        "unserved",
                        "after_cancel",
                        "unresolved",
                    )
                )
            )


if __name__ == "__main__":
    main()
