"""Matched, finite-language order replay. No language model or live actuator."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter
from unicodedata import normalize

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
FORMS = json.loads((ROOT / "sentences.json").read_text(encoding="utf-8"))
POLICIES = ("arrival", "version", "confirmed", "deadline")
SCENES = ("unchanged", "switch", "cancel", "renew")
CHANNELS = ("ordered", "jitter", "outage")
SEED = 87729
N = 4096
OPEN, END, MISSING = 8, 20, 99


def sentence(f, code):
    if code < 4:
        return f["give" if code < 2 else "stop"][code % 2]
    # The previous item is explicitly forbidden; the other one is requested.
    glue = "" if f["id"] in ("vi-Hani", "zh-Hans", "ja-Jpan") else " "
    return f["stop"][code - 4] + glue + f["give"][1 - (code - 4)]


def normalize_bytes(t):
    return normalize("NFC", t).encode("utf-8")


def parse(device):
    # Exact UTF-8 matching for a small closed grammar. -1 = abstain; 0 = stop.
    def key(t):
        z = normalize_bytes(t)
        if len(z) > 128 or 0 in z:
            raise ValueError("Unsupported sentence")
        return list(z.ljust(128, b"\0"))

    lex = torch.tensor(
        [[key(sentence(f, j)) for j in range(6)] for f in FORMS],
        dtype=torch.uint8,
        device=device,
    )
    raw = []
    for f in FORMS:
        row = [normalize("NFD", sentence(f, j)) for j in range(6)]
        row.extend([f["give"][0][:-1], "?", f["stop"][0] + " " + f["give"][0]])
        raw.append(list(map(key, row)))
    queries = torch.tensor(raw, dtype=torch.uint8, device=device)
    equal = (queries[:, :, None, :] == lex[:, None, :, :]).all(-1)
    labels = torch.tensor([1, 2, 0, 0, 2, 1], device=device)
    ids = equal.long().argmax(-1)
    result = torch.where(equal.sum(-1) == 1, labels[ids], -1)
    assert result.tolist() == [[1, 2, 0, 0, 2, 1, -1, -1, -1]] * len(FORMS)
    return result


def tape():
    rng = np.random.default_rng(SEED)
    idx = np.arange(N)
    mode = idx % 4
    drink = (idx // 4) % 2
    edited = mode != 0
    v2 = np.choose(mode, [drink, 4 + drink, 2 + drink, drink])
    truth = np.choose(mode, [1 + drink, 2 - drink, 0 * drink, 1 + drink])
    # Identical message path under jitter and outage. Only the independent
    # final-version channel changes. Source closes edits at tick 4.
    a = rng.integers(1, 16, N)
    b = np.where(rng.random(N) < 0.08, MISSING, 4 + rng.integers(1, 13, N))
    seal = 4 + rng.integers(1, 9, N)
    outage = np.where(rng.random(N) < 0.25, MISSING, seal)
    cases = []
    for channel in CHANNELS:
        t1, t2, ts = (
            (np.ones(N, int), np.full(N, 5), np.full(N, 6))
            if channel == "ordered"
            else (a, b, seal if channel == "jitter" else outage)
        )
        cases.append(
            np.stack(
                [
                    mode,
                    drink,
                    v2,
                    t1,
                    np.where(edited, t2, MISSING),
                    ts,
                    1 + edited.astype(int),
                    truth,
                ],
                axis=-1,
            )
        )
    return np.stack(cases)


def simulation(t, lookup):
    # Rows are independent schedules, broadcast over writing systems and policies.
    _, c1, c2, a, b, ts, last, _ = t.unbind(-1)
    actions = [lookup[:, c] for c in (c1, c2)]
    seen = torch.zeros_like(a)
    latest = seen.clone()
    size = (len(POLICIES), len(FORMS), *a.shape)
    done = torch.full(size, -1, dtype=torch.long, device=t.device)
    when = torch.full_like(done, MISSING)
    version = torch.zeros_like(done)
    for now in range(END + 1):
        # On ties, consume v1 then v2 before service.
        latest = torch.where(b == now, 2, torch.where(a == now, 1, latest))
        seen = torch.maximum(seen, latest)
        if now < OPEN:
            continue
        chosen = torch.stack(
            (
                latest,
                seen,
                torch.where((ts <= now) & (seen == last), seen, 0),
                seen if now == END else torch.zeros_like(seen),
            )
        )[:, None]
        meaning = torch.where(chosen == 1, actions[0], actions[1])
        commit = (done < 0) & (chosen > 0) & (meaning >= 0)
        done = torch.where(commit, meaning, done)
        when = torch.where(commit, now, when)
        version = torch.where(commit, chosen, version)
    return torch.stack((done, when, version), -1)


def scalar(row, policy):
    mode, drink, _, a, b, ts, _, truth = map(int, row)
    events = [(a, 1, drink + 1)]
    if mode:
        events.append((b, 2, truth))
    for now in range(OPEN, END + 1):
        if policy == "deadline" and now < END:
            continue
        pending = [v for v in events if v[0] <= now]
        if not pending:
            continue
        if policy == "arrival":
            _, version, action = max(pending)
        else:
            _, version, action = max(pending, key=lambda v: v[1])
            if policy == "confirmed" and (now < ts or version != len(events)):
                continue
        return action, now, version
    return -1, MISSING, 0


def measure(rows, out):
    action, time, version = out.T
    truth = rows[:, -1]
    live = truth > 0
    sent = action > 0
    committed = action >= 0
    correct = (action == truth) & live
    return {
        "tasks": len(rows),
        "live": int(live.sum()),
        "correct": int(correct.sum()),
        "wrong_drink": int((sent & live & ~correct).sum()),
        "after_cancel": int((sent & ~live).sum()),
        "unserved": int((~sent & live).sum()),
        "stale": int((committed & (version != rows[:, -2])).sum()),
        "resolved": int(committed.sum()),
        "mean_wait_capped": float((np.minimum(time, END) - OPEN).mean()),
    }


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def run(device, check):
    data = tape()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t = torch.tensor(data, device=device)
    start = perf_counter()
    lookup = parse(device)
    results = simulation(t, lookup).cpu().numpy()
    elapsed = perf_counter() - start
    assert np.array_equal(results, np.broadcast_to(results[:, 0:1], results.shape))
    oracle = np.array(
        [[[scalar(row, p) for row in ch] for ch in data] for p in POLICIES]
    )
    np.testing.assert_array_equal(results[:, 0], oracle)
    # A malformed copy must abstain; an earlier unsupported message must not
    # prevent the valid corrected request from executing.
    tiny = torch.tensor(
        [[[0, 6, 0, 1, MISSING, 6, 1, 1], [1, 6, 4, 1, 10, 7, 2, 2]]], device=device
    )
    edge = simulation(tiny, lookup)
    assert (edge[:, :, 0, 0, 0] == -1).all() and (edge[:, :, 0, 1, 0] == 2).all()
    # Independent source completeness and confirmation are not interchangeable.
    assert (
        (results[2, ..., 0] == data[None, ..., -1]) | (results[2, ..., 0] == -1)
    ).all()
    assert np.array_equal(results[0, :, 0], results[2, :, 0])
    assert np.array_equal(results[:2, :, 1], results[:2, :, 2])
    assert np.array_equal(results[3, :, 1], results[3, :, 2])
    # Counterfactual corruption: dropping a negation produces an in-vocabulary
    # request with the same version. No protocol arm checks payload integrity.
    corruption = torch.tensor([[[2, 0, 0, 1, 5, 6, 2, 0]]], device=device)
    assert (simulation(corruption, lookup)[..., 0] == 1).all()
    summary = []
    ledger = []
    for ci, channel in enumerate(CHANNELS):
        for pi, policy in enumerate(POLICIES):
            out = results[pi, 0, ci]
            for scene in ("all", *SCENES):
                mask = (
                    data[ci, :, 0] >= 0
                    if scene == "all"
                    else data[ci, :, 0] == SCENES.index(scene)
                )
                metrics = measure(data[ci, mask], out[mask])
                if scene == "all":
                    print(channel, policy, metrics)
                summary.append(
                    dict(channel=channel, policy=policy, scene=scene, **metrics)
                )
        for i, row in enumerate(data[ci]):
            mode, first, second, a, b, seal, last, truth = row
            d = {
                "channel": channel,
                "id": i,
                "scene": SCENES[mode],
                "v1": first,
                "v2": second if last == 2 else "",
                "arrival1": a,
                "arrival2": b,
                "seal": seal,
                "final_version": last,
                "expected": truth,
            }
            for pi, p in enumerate(POLICIES):
                d[p], d[p + "_tick"], d[p + "_version"] = results[pi, 0, ci, i]
            ledger.append(d)
    witness = next(
        r
        for r in ledger
        if r["channel"] == "jitter"
        and r["scene"] == "switch"
        and r["v1"] == 0
        and r["arrival2"] < r["arrival1"] < OPEN
        and r["seal"] > OPEN
    )
    witness = {
        k: int(v) if isinstance(v, np.integer) else v for k, v in witness.items()
    }
    info = {
        "seed": SEED,
        "per_channel": N,
        "forms": [f["id"] for f in FORMS],
        "scenarios": list(SCENES),
        "open": OPEN,
        "end": END,
        "missing": MISSING,
        "device": device,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
        "compute_seconds": elapsed,
        "policy_replays": int(np.prod(results.shape[:-1])),
        "peak_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
        "witness": witness,
    }
    print(info)
    if check:
        for path, records in (("summary.csv", summary), ("ledger.csv", ledger)):
            with (ROOT / path).open(encoding="utf-8", newline="") as f:
                assert list(csv.DictReader(f)) == [
                    {k: str(v) for k, v in row.items()} for row in records
                ]
        saved = json.loads((ROOT / "run.json").read_text())
        for k in (
            "seed",
            "per_channel",
            "forms",
            "scenarios",
            "open",
            "end",
            "missing",
            "witness",
            "policy_replays",
        ):
            assert info[k] == saved[k]
    else:
        save_csv(ROOT / "summary.csv", summary)
        save_csv(ROOT / "ledger.csv", ledger)
        (ROOT / "run.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(4)
    run(args.device, args.check)
