"""Finite checks: axis permutations, a face twist, and the order of replies."""

import csv
import json
from itertools import permutations, product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
ORDER = ("none", "CH", "DE", "NL")


def delta(t):
    """Discriminant of det(x A + y B) for a batch of 2 x 2 x 2 tensors."""
    a, b = t[:, 0], t[:, 1]

    def det(v):
        return v[:, 0, 0] * v[:, 1, 1] - v[:, 0, 1] * v[:, 1, 0]

    p, r = det(a), det(b)
    return (det(a + b) - p - r) ** 2 - 4 * p * r


def stabilizer(t, f):
    # Sparse witnesses eliminate permutations that move an opposite pair or
    # split a parity tetrahedron. Verify every survivor on the whole space.
    perms = np.array(list(permutations(range(8))))
    probes = np.array([[int(j in (i, 7 - i)) for j in range(8)] for i in range(4)])
    even = np.array([1, 0, 0, 1, 0, 1, 1, 0])

    def evaluate(v):
        return delta(v.reshape(-1, 2, 2, 2)) % 3

    keep = perms
    for probe in probes:
        keep = keep[evaluate(probe[keep]) == 1]
    pairs = len(keep)
    keep = keep[evaluate(even[keep]) == 1]
    for perm in keep:
        np.testing.assert_array_equal(evaluate(t.reshape(-1, 8)[:, perm]), f)
    return {
        "tested": len(perms),
        "preserve_opposites": pairs,
        "preserve_value": len(keep),
    }


def finite():
    t = np.array(list(product(range(3), repeat=8)), dtype=np.int64).reshape(-1, 2, 2, 2)
    f = delta(t) % 3
    for perm in permutations((1, 2, 3)):
        for flip in product((1, -1), repeat=3):
            view = t.transpose(0, *perm)[:, :: flip[0], :: flip[1], :: flip[2]]
            np.testing.assert_array_equal(delta(view) % 3, f)
    twist = t.copy()
    twist[:, 0] = np.rot90(t[:, 0], axes=(1, 2))
    after = delta(twist) % 3
    counts = np.bincount(f)
    np.testing.assert_array_equal(np.bincount(after), counts)
    i = int(np.flatnonzero(f != after)[0])
    return {
        "field": 3,
        "corner_permutations": stabilizer(t, f),
        "tensors": len(f),
        "axis_symmetries": 48,
        "one_face_changes": int((f != after).sum()),
        "histogram": counts.tolist(),
        "example": {"cube": t[i].tolist(), "before": int(f[i]), "after": int(after[i])},
    }


def vote(r):
    for x in ORDER[1:]:
        if r.count(x) >= 2:
            return x
    return ORDER[0]


def reply_slices():
    with (ROOT / "reply_tensor.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for model in ("independent", "shared"):
        total = 0
        changes = 0
        changed_votes = 0
        occupied = 0
        for country in ORDER[1:]:
            block = [
                r for r in rows if r["model"] == model and r["intended"] == country
            ]
            assert len(block) == 64
            for r in block:
                x = tuple(r[col] for col in ("first", "second", "third"))
                n = int(r["count"])
                changed_votes += n * any(vote(y) != vote(x) for y in permutations(x))
                changes += n * (x[0] != x[2])
                total += n
                occupied += int(n > 0)
        out[model] = {
            "cases": total,
            "occupied_out_of_192": occupied,
            "first_vs_last_changed": changes,
            "majority_changed": changed_votes,
        }
    return out


if __name__ == "__main__":
    checks = {"reply_order": reply_slices(), "binary_axes": finite()}
    (ROOT / "blocks.json").write_text(json.dumps(checks, indent=2) + "\n")
    print(checks)
