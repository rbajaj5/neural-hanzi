"""Bounded clarification with the original seven-language order and delay tapes."""

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
PREV = ROOT.parent / "semantic_queue"
sys.path.insert(0, str(PREV))
from cases import FORMS, base, pairs
from experiment_v2 import message
from verify import action, compare, meaning

SEED = 8125
TRIALS = 16
DEADLINE = base.END
# Total first-question delay for missing messages is at most this many ticks
# after finality becomes visible at the dispenser. Contradictions need no grace.
GRACE = 4
TIMEOUT = 7
QUERY = "Please restate your final order, including what you do not want."
# Probability masses in percent, shared across languages and decision policies.
FAULTS = {
    "faithful": 68,
    "silence": 10,
    "old_version": 6,
    "other_order": 4,
    "changed": 8,
    "unclear": 4,
}
POLICIES = ("hold", "trust_any", "identity_only", "ask_once", "ask_twice", "echo_once")
MISSING = base.MISSING


def words():
    book = {(r["tag"], r["source_id"], r["kind"]): r for r in pairs()}
    data = []
    for f in FORMS:
        for code in range(6):
            tag = f["id"]
            initial = message(book, tag, code, "mixed")
            honest = book[tag, code, "rephrase" if code in (2, 3) else "intact"]
            changed = book[
                tag, code, "drop_negation" if code in (2, 3) else "swap_drink"
            ]
            data.append(
                {
                    "tag": tag,
                    "code": code,
                    "source": initial["source"],
                    "initial": initial["received"],
                    "faithful": honest["received"],
                    "changed": changed["received"],
                    "unclear": "?",
                }
            )
    return data


def compile_text(device):
    # Parse whole messages before the batch replay. Each reply has a raw action
    # and a separate semantic check against the correct order at the register.
    keys = ["source", "initial", "faithful", "changed", "unclear"]
    slots = [
        [meaning(r["tag"], r[k], single=k != "source") for k in keys] for r in words()
    ]
    x = torch.tensor(slots, device=device).reshape(len(FORMS), 6, len(keys))
    decoded = torch.tensor([action(i) for i in range(16)], device=device)[x]
    # Cross every reference with every possible reply, including another
    # customer's response. The comparison uses parsed text, not message IDs.
    matched = compare(x[:, :, None, 0, None], x[:, None, :, :]) == 1
    return decoded, matched


def reply_tape(seed, n):
    rng = np.random.default_rng(seed)
    lag = rng.integers(1, 8, (2, n))
    kind = np.searchsorted(
        np.cumsum(list(FAULTS.values())), rng.integers(0, 100, (2, n)), side="right"
    )
    return np.stack([lag, kind], axis=-1)


def observed(t, table, grace=GRACE):
    # No access to scene labels or expected actions here. The register supplies
    # the final version AND a comparator for it, not permission to act from it.
    _, first, second, t1, t2, seal, last, _ = t.unbind(-1)
    code = torch.where(last == 1, first, second)
    arrival = torch.where(last == 1, t1, t2)
    decoded, match = table
    valid = match[:, code, code, 1] & (decoded[:, code, 1] >= 0)
    available = torch.maximum(arrival, seal).clamp(min=base.OPEN)
    done = torch.where(valid & (available <= DEADLINE), available, MISSING)
    original = torch.where(done <= DEADLINE, decoded[:, code, 1], -1)
    # Ask as soon as we see a mismatch; if absent, give the original a grace period.
    # A valid original at the same tick always wins, even after a question.
    opening = seal.clamp(min=base.OPEN)
    mismatch = torch.where(valid, MISSING, arrival)
    ask = torch.maximum(opening, torch.minimum(mismatch, opening + grace))
    ask = torch.where((ask < done) & (ask < DEADLINE), ask, MISSING)
    return code, last, done, original, ask


def evaluate(t, table, replies, policy, grace=GRACE):
    """Rows [form, channel, order]. One final action; up to two sequential prompts."""
    if policy not in POLICIES:
        raise ValueError(policy)
    decoded, match = table
    code, last, when, out, ask = observed(t, table, grace)
    version = torch.where(out >= 0, last, 0)
    winner = torch.zeros_like(out)
    asks = torch.zeros_like(out)
    if policy == "hold":
        ask = torch.full_like(ask, MISSING)
    detail = []
    order = torch.arange(t.shape[-2], device=t.device)
    for index in range(2):
        lag, kind = replies[index].unbind(-1)
        sent = ask < MISSING
        asks += sent.long()
        # The environment, not the policy, constructs replies. An old answer
        # comes from version 1 (or 0 before first order); cross-talk uses a
        # neighbouring customer's text, with that customer's actual order ID.
        rid = torch.where(kind == 3, (order + 1) % len(order), order)
        rversion = torch.where(kind == 2, last - 1, last[:, rid])
        content = torch.where(kind == 2, t[:, :, 1], code[:, rid])
        textcol = torch.where(
            kind == 4, 3, torch.where(kind == 5, 4, 1 if policy == "echo_once" else 2)
        )
        response = decoded[:, content, textcol]
        semantic = match[:, code, content, textcol]
        identity = (rid == order) & (rversion == last)
        returned = torch.where(sent & (kind != 1), ask + lag, MISSING)
        ok = (response >= 0) & (returned <= DEADLINE) & (returned < when)
        if policy != "trust_any":
            ok &= identity
        if policy not in ("trust_any", "identity_only"):
            ok &= semantic
        detail.extend([ask, returned, torch.where(sent, kind, -1)])
        out = torch.where(ok, response, out)
        version = torch.where(ok, rversion, version)
        winner = torch.where(ok, index + 1, winner)
        when = torch.where(ok, returned, when)
        retry = torch.minimum(returned, ask + TIMEOUT)
        ask = torch.where(
            (policy == "ask_twice") & sent & (retry < when) & (retry < DEADLINE),
            retry,
            MISSING,
        )
    return torch.stack([out, when, version, asks, winner, *detail], -1)


def metrics(data, trace):
    stats = base.measure(data, trace[:, :3])
    truth = data[:, -1]
    act = trace[:, 0]
    stats.update(
        canceled_ok=int(((truth == 0) & (act == 0)).sum()),
        false_cancel=int(((truth > 0) & (act == 0)).sum()),
        unresolved=int((act < 0).sum()),
        questions=int(trace[:, 3].sum()),
        asked_orders=int((trace[:, 3] > 0).sum()),
        via_first=int((trace[:, 4] == 1).sum()),
        via_retry=int((trace[:, 4] == 2).sum()),
        late=int(((trace[:, [6, 9]] > DEADLINE) & (trace[:, [6, 9]] < MISSING)).sum()),
        silence=int((trace[:, [7, 10]] == 1).sum()),
    )
    assert stats["unresolved"] + stats["resolved"] == len(data)
    assert sum(
        stats[k]
        for k in [
            "correct",
            "wrong_drink",
            "after_cancel",
            "canceled_ok",
            "false_cancel",
            "unresolved",
        ]
    ) == len(data)
    return stats


def run_batch(tape, device, seeds):
    table = compile_text(device)
    t = torch.as_tensor(tape, device=device)
    # Byte-for-byte outcome comparison with the original simulator including ticks.
    ids = torch.arange(6, device=device)
    old = base.simulation(
        t, torch.where(table[1][:, ids, ids, 1], table[0][:, :, 1], -1)
    )[2]
    output = []
    for seed in seeds:
        replies = torch.as_tensor(reply_tape(seed, t.shape[-2]), device=device)
        batch = torch.stack([evaluate(t, table, replies, p) for p in POLICIES])
        assert torch.equal(old, batch[0, ..., :3])
        # Only compress identical traces after checking every form on this device.
        assert torch.equal(batch, batch[:, :1].expand_as(batch))
        output.append(batch[:, 0].cpu().numpy())
    return np.stack(output)


def grace_sweep(data, device, seeds):
    t = torch.as_tensor(data[1:2], device=device)
    table = compile_text(device)
    rows = []
    for seed in seeds:
        replies = torch.as_tensor(reply_tape(seed, base.N), device=device)
        for grace in (0, 2, 4, 6, 8):
            result = evaluate(t, table, replies, "ask_twice", grace)
            assert torch.equal(result, result[:1].expand_as(result))
            stats = metrics(data[1], result[0, 0].cpu().numpy())
            assert not any(
                stats[k]
                for k in ("after_cancel", "wrong_drink", "false_cancel", "stale")
            )
            rows.append({"seed": seed, "grace": grace, **stats})
    return rows


def validate_prior(rows):
    with (PREV / "replay.csv").open(encoding="utf8") as f:
        old = {
            (r["tag"], r["channel"]): r
            for r in csv.DictReader(f)
            if (r["stress"], r["policy"], r["gate"])
            == ("mixed", "confirmed", "session")
        }
    hold = [r for r in rows if r["policy"] == "hold"]
    assert len(hold) == len(old) == len(FORMS) * len(base.CHANNELS)
    for row in hold:
        before = old[row["tag"], row["channel"]]
        for k in (
            "correct",
            "unserved",
            "after_cancel",
            "wrong_drink",
            "stale",
            "unresolved",
            "mean_wait_capped",
        ):
            assert float(before[k]) == row[k]


def summarize(data, batch, seed):
    totals = []
    for pi, p in enumerate(POLICIES):
        for ci, ch in enumerate(base.CHANNELS):
            totals.append(
                {
                    "seed": seed,
                    "policy": p,
                    "channel": ch,
                    **metrics(data[ci], batch[pi, ci]),
                }
            )
    return totals


def ledger(data, batch):
    """Jitter tape with one row per order. All forms agree or run_batch stops."""
    ci = base.CHANNELS.index("jitter")
    traces = batch[:, ci]
    led = []
    for i, r in enumerate(data[ci]):
        row = dict(
            zip(
                ("scene", "first", "second", "at1", "at2", "seal", "last", "truth"),
                map(int, r),
                strict=True,
            )
        )
        row["order"] = i
        for policy, vals in zip(POLICIES, traces[:, i], strict=True):
            for k, v in zip(
                (
                    "action",
                    "when",
                    "version",
                    "asks",
                    "winner",
                    "ask1",
                    "reply1",
                    "kind1",
                    "ask2",
                    "reply2",
                    "kind2",
                ),
                vals,
                strict=True,
            ):
                if policy == "ask_twice" or k in ("action", "when"):
                    row[policy + "_" + k] = int(v)
        led.append(row)
    return led


def main():
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.cuda.reset_peak_memory_stats()
    data = base.tape()
    seeds = range(SEED, SEED + TRIALS)
    start = time.perf_counter()
    runs = run_batch(data, "cuda", seeds)
    elapsed = time.perf_counter() - start
    np.testing.assert_array_equal(runs, run_batch(data, "cpu", seeds))
    sweep = grace_sweep(data, "cuda", seeds)
    assert sweep == grace_sweep(data, "cpu", seeds)
    all_rows = [
        r for seed, b in zip(seeds, runs, strict=True) for r in summarize(data, b, seed)
    ]
    detail = [
        {"tag": f["id"], **r} for f in FORMS for r in all_rows if r["seed"] == SEED
    ]
    validate_prior(detail)
    for row in all_rows:
        if row["policy"] in ("hold", "ask_once", "ask_twice", "echo_once"):
            assert not any(
                row[k] for k in ("wrong_drink", "after_cancel", "false_cancel", "stale")
            )
    for filename, rows in [
        ("by_form.csv", detail),
        ("sensitivity.csv", all_rows),
        ("grace.csv", sweep),
        ("ledger.csv", ledger(data, runs[0])),
        ("replies.csv", words()),
    ]:
        base.save_csv(ROOT / filename, rows)
    run = {
        "device": torch.cuda.get_device_name(),
        "cuda": torch.version.cuda,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "seed": base.SEED,
        "orders": base.N,
        "reply_seed": SEED,
        "seeds": TRIALS,
        "forms": [f["id"] for f in FORMS],
        "languages": len({f["name"] for f in FORMS}),
        "prompt": QUERY,
        "deadline": DEADLINE,
        "grace": GRACE,
        "timeout": TIMEOUT,
        "fault_pct": FAULTS,
        "latency_ticks": [1, 7],
        "gpu_batch_wall_s": round(elapsed, 4),
        "peak_allocated": torch.cuda.max_memory_allocated(),
        "cpu_match": True,
        "prior_match": True,
    }
    (ROOT / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    print(run)
    for r in all_rows:
        if r["seed"] == SEED and r["channel"] == "jitter":
            print(r)


if __name__ == "__main__":
    main()
