"""Matched clarification events over cached real retrieval outcomes."""

import csv
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
SETUP = json.loads((ROOT.parent / "clarify_queue" / "run.json").read_text())
FIRST = SETUP["reply_seed"]
NSEEDS = 256
WINDOW = 12
TYPES = list(SETUP["fault_pct"])
SCOPES = ["raw", "CH", "DE", "NL"]
ASK = "Which jurisdiction should I search?"
ARMS = (
    "as_is",
    "context_CH",
    "ideal_reply",
    "any_reply",
    "verified_once",
    "verified_retry",
    "fallback_CH",
)


def tape(n):
    # Maintain common random numbers across retrieval methods. Reuse the
    # original one-question-plus-retry fault model, not a human timing study.
    batches = []
    for seed in range(FIRST, FIRST + NSEEDS):
        rng = np.random.default_rng(seed)
        lags = rng.integers(1, 8, (2, n))
        category = np.searchsorted(
            np.cumsum(list(SETUP["fault_pct"].values())),
            rng.integers(0, 100, (2, n)),
            side="right",
        )
        # Stale or misaddressed traffic can also say Switzerland.
        other = rng.integers(1, 4, (2, n))
        wrong = rng.integers(2, 4, (2, n))
        batches.append(np.stack((lags, category, other, wrong), -1))
    return np.stack(batches)


def policies(draw):
    lag, kind, other, wrong = draw.unbind(-1)
    assert TYPES == [
        "faithful",
        "silence",
        "old_version",
        "other_order",
        "changed",
        "unclear",
    ]
    order = torch.arange(lag.shape[-1], device=draw.device)
    response_id = torch.where(kind == 3, (order + 1) % len(order), order)
    version = torch.where(kind == 2, 1, 2)
    text = torch.where(
        kind == 4, wrong, torch.where((kind == 2) | (kind == 3), other, 1)
    )
    text = torch.where((kind == 1) | (kind == 5), -1, text)
    readable = text > 0
    verified = readable & (response_id == order) & (version == 2) & (text == 1)
    after = torch.where(kind == 1, 7, lag)
    z = torch.zeros_like(text[:, 0])
    one = z + 1
    start = after[:, 0]
    check1 = verified[:, 0]
    again = (~check1) & (start < WINDOW)
    second = start + after[:, 1]
    ok2 = again & verified[:, 1] & (second <= WINDOW)
    final = torch.where(check1, text[:, 0], torch.where(ok2, text[:, 1], -1))
    q = one + again.long()
    waits = torch.where(again, second.clamp(max=WINDOW), start)
    single = torch.where(check1, text[:, 0], -1)
    # scope (-1 = no answer), questions, elapsed ticks, bad ID/version used
    return {
        "as_is": (z, z, z, z),
        "context_CH": (one, z, z, z),
        "ideal_reply": (one, one, lag[:, 0], z),
        "any_reply": (
            text[:, 0],
            one,
            start,
            (
                readable[:, 0] & ((response_id[:, 0] != order) | (version[:, 0] != 2))
            ).long(),
        ),
        "verified_once": (single, one, start, z),
        "verified_retry": (final, q, waits, z),
        "fallback_CH": (torch.where(final < 0, one, final), q, waits, z),
    }


def read_counts(split, method):
    with (ROOT / "counts.csv").open() as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["split"] == split and r["backend"] == method
        ]
    group = {k: [r for r in rows if r["scope"] == k] for k in SCOPES}
    base = group["raw"]
    assert len(base) == (10 if split == "val" else 1139)
    for sample in group.values():
        for a, b in zip(base, sample, strict=True):
            assert all(a[k] == b[k] for k in ("fold", "row", "gold", "reachable"))
            assert np.isclose(
                float(b["f1"]),
                2 * int(b["hits"]) / (int(b["predicted"]) + int(b["gold"])),
            )
    return group


def summarize(groups, device):
    values = np.array([[float(r["f1"]) for r in groups[k]] for k in SCOPES])
    rng = np.random.default_rng(211)
    delta = values[1] - values[0]
    boot = rng.choice(delta, (5000, len(delta)), replace=True).mean(axis=1)
    stats = {
        "n": len(delta),
        "mean_f1": {s: float(v.mean()) for s, v in zip(SCOPES, values, strict=True)},
        "delta": float(delta.mean()),
        "paired_percentiles": np.quantile(boot, [0.025, 0.975]).tolist(),
        "improved": int((delta > 0).sum()),
        "worse": int((delta < 0).sum()),
        "tied": int((delta == 0).sum()),
        "gold": sum(int(r["gold"]) for r in groups["raw"]),
        "reachable": sum(int(r["reachable"]) for r in groups["raw"]),
        "hits": {s: sum(int(r["hits"]) for r in groups[s]) for s in SCOPES},
    }
    matrix = torch.tensor(values, device=device)
    outcomes = policies(torch.tensor(tape(len(delta)), device=device))
    stats["arms"] = {}
    for arm, (scope, asks, wait, stale) in outcomes.items():
        live = scope >= 0
        x = matrix[scope.clamp_min(0), torch.arange(len(delta), device=device)] * live
        rate = live.double().mean().item()
        avg = x.mean().item()
        stats["arms"][arm] = {
            "f1": avg,
            "coverage": rate,
            "conditional_f1": avg / rate,
            "questions": asks.double().mean().item(),
            "ticks": wait.double().mean().item(),
            "bad_binding": stale.double().mean().item(),
            "conflicting_scope": (scope > 1).double().mean().item(),
            "seed_range": [x.mean(1).min().item(), x.mean(1).max().item()],
        }
    return stats


def main():
    torch.set_num_threads(2)
    assert torch.cuda.is_available()
    stats = {
        "device": torch.cuda.get_device_name(),
        "seed": FIRST,
        "schedules": NSEEDS,
        "deadline": WINDOW,
        "prompt": ASK,
        "fault_pct": SETUP["fault_pct"],
    }
    for split in ["val", "cv"]:
        for method in ["tfidf", "hybrid"]:
            group = read_counts(split, method)
            row = summarize(group, "cuda")
            cpu = summarize(group, "cpu")
            for arm in ARMS:
                for k, v in row["arms"][arm].items():
                    np.testing.assert_allclose(v, cpu["arms"][arm][k], atol=1e-10)
            for arm in ["context_CH", "ideal_reply", "fallback_CH"]:
                assert np.isclose(row["arms"][arm]["f1"], row["mean_f1"]["CH"])
            stats[split + "_" + method] = row
            print(split, method, {k: v for k, v in row.items() if k != "arms"})
            for arm, v in row["arms"].items():
                print(
                    arm,
                    *[
                        round(v[k], 6)
                        for k in (
                            "f1",
                            "coverage",
                            "conditional_f1",
                            "questions",
                            "ticks",
                            "conflicting_scope",
                        )
                    ],
                )
    (ROOT / "results.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
