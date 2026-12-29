"""Join a jurisdiction retrieval tensor to single replies, retries and triples."""

import csv
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
COUNTRIES = ("CH", "DE", "NL")
SEED = 8125
N = 256
DEADLINE = 12
MISSING = -1


def read(name):
    with (ROOT / name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def cube(device):
    rows = read("tensor.csv")
    q = len(read("tasks.csv")) * 2
    t = torch.tensor([int(r["hit"]) for r in rows], device=device).view(q, 3, 3)
    ranked = read("rankings.csv")
    for i, r in enumerate(rows):
        assert (int(r["q"]), r["intended"], r["searched"]) == (
            i // 9,
            COUNTRIES[(i // 3) % 3],
            COUNTRIES[i % 3],
        )
        assert int(r["hit"]) == int(r["answer"] == r["target"])
        assert r["answer"] == ranked[(i // 9) * 3 + i % 3]["predicted"]
    pooled = torch.tensor(
        [COUNTRIES.index(r["pooled"].split(":")[0]) for r in ranked], device=device
    ).view(q, 3)
    assert torch.equal(pooled, pooled[:, :1].expand_as(pooled))
    return t, pooled


def messages(q, device, shared):
    # Same first response across conditions. Shared means perfect dependence
    # of the two other reply contents and failures, not their arrival times.
    scenes = []
    for seed in range(SEED, SEED + N):
        rng = np.random.default_rng(seed)
        shape = (q, 3, 3)
        lag = rng.integers(1, 8, shape)
        kind = np.searchsorted(
            [68, 78, 84, 88, 96, 100], rng.integers(0, 100, shape), side="right"
        )
        other = rng.integers(0, 3, shape)
        shift = rng.integers(1, 3, shape)
        scenes.append(np.stack((lag, kind, other, shift), -1))
    tape = torch.as_tensor(np.stack(scenes), device=device)
    if shared:
        tape[..., 1:, 1:] = tape[..., :1, 1:].clone()
    lag, kind, other, shift = tape.unbind(-1)
    # Environment alone generates the intended country; the controller
    # sees only messages, identities, observed versions and simulated delays.
    target = torch.arange(3, device=device)[None, None, :, None]
    text = torch.where(
        (kind == 2) | (kind == 3),
        other,
        torch.where(kind == 4, (target + shift) % 3, target),
    )
    text = torch.where((kind == 1) | (kind == 5), MISSING, text)
    request = torch.arange(q * 3, device=device).view(1, q, 3, 1)
    rid = torch.where(kind == 3, (request + 1) % (q * 3), request)
    version = torch.where(kind == 2, 1, 2)
    return text, torch.where(kind == 1, 7, lag), rid, version


def majority(checked):
    # Exact 3-way decision, no plurality tie break. -1 never votes.
    a, b, c = checked.unbind(-1)
    return torch.where(
        (a >= 0) & ((a == b) | (a == c)),
        a,
        torch.where((b >= 0) & (b == c), b, MISSING),
    )


def route(text, lag, rid, version):
    q = text.shape[1]
    request = torch.arange(q * 3, device=text.device).view(1, q, 3, 1)
    checked = torch.where((rid == request) & (version == 2), text, MISSING)
    first = checked[..., 0]
    retry = first < 0
    total = lag[..., 0] + lag[..., 1]
    single = lag[..., 0]
    one = torch.ones_like(first)
    dual = torch.where(retry & (total <= DEADLINE), checked[..., 1], first)
    return {
        "trust_one": (text[..., 0], one, single),
        "bound_one": (first, one, single),
        "bound_retry": (
            dual,
            one + retry.long(),
            torch.where(retry, total.clamp_max(DEADLINE), single),
        ),
        "triple": (majority(checked), 3 * one, lag.max(-1).values),
    }, checked


def metrics(t, route, asks, wait):
    target = torch.arange(3, device=t.device)[None, None, :]
    live = route >= 0
    chosen = (
        t[
            torch.arange(len(t), device=t.device)[None, :, None],
            target,
            route.clamp_min(0),
        ].bool()
        & live
    )
    per_seed = chosen.double().mean((1, 2))
    wrong = (route != target) & live
    wrong_article = (route == target) & ~chosen
    mean = lambda x: x.double().mean().item()
    assert torch.all(chosen.int() + wrong + wrong_article + (~live) == 1)
    return {
        "top1": mean(chosen),
        "wrong_country": mean(wrong),
        "wrong_article_in_country": mean(wrong_article),
        "unresolved": mean(~live),
        "answered_top1": mean(chosen) / mean(live),
        "questions": mean(asks),
        "ticks": mean(wait),
        "by_country": {c: mean(chosen[:, :, j]) for j, c in enumerate(COUNTRIES)},
        "schedule_range": [per_seed.min().item(), per_seed.max().item()],
    }


def run(device):
    t, pooled = cube(device)
    zero = torch.zeros_like(pooled)[None]
    true_route = torch.arange(3, device=device)[None, None, :].expand_as(zero)
    result = {
        "pooled": metrics(t, pooled[None], zero, zero),
        "oracle": metrics(t, true_route, zero, zero),
    }
    counts = []
    for model in ("independent", "shared"):
        arms, replies = route(*messages(len(t), device, model == "shared"))
        for name, vals in arms.items():
            result[model + "_" + name] = metrics(t, *vals)
        # Full ordered joint histogram [intended country, r1, r2, r3];
        # a missed or unbound reply occupies its own cell, never country 0.
        tri = ((replies + 1) * torch.tensor([16, 4, 1], device=device)).sum(-1)
        for i, country in enumerate(COUNTRIES):
            hist = torch.bincount(tri[:, :, i].flatten(), minlength=64).cpu().tolist()
            assert sum(hist) == N * len(t)
            for cell, n in enumerate(hist):
                v = ["none", *COUNTRIES]
                counts.append(
                    {
                        "model": model,
                        "intended": country,
                        "first": v[cell // 16],
                        "second": v[(cell // 4) % 4],
                        "third": v[cell % 4],
                        "count": n,
                    }
                )
    return result, counts


def main():
    torch.set_num_threads(2)
    assert torch.cuda.is_available()
    result, hist = run("cuda")
    cpu, chist = run("cpu")
    assert hist == chist
    for policy, values in result.items():
        for key, value in values.items():
            if key == "by_country":
                np.testing.assert_allclose(
                    list(value.values()),
                    list(cpu[policy][key].values()),
                    rtol=0,
                    atol=1e-10,
                )
            else:
                np.testing.assert_allclose(value, cpu[policy][key], rtol=0, atol=1e-10)
        print(policy, *[round(v, 5) for v in list(values.values())[:7]])
    with (ROOT / "reply_tensor.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=hist[0], lineterminator="\n")
        w.writeheader()
        w.writerows(hist)
    out = {
        "seeds": N,
        "first_seed": SEED,
        "deadline": DEADLINE,
        "cpu_check": True,
        "gpu": torch.cuda.get_device_name(),
        "metrics": result,
    }
    (ROOT / "results.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
