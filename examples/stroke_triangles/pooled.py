"""Optional pooled-strokes calculation. Use the supplied C++17 sweep."""

import argparse
import json
import math
import subprocess
from collections import Counter
from fractions import Fraction
from pathlib import Path

from triangles import S, bounds, corpus, rounded, segments


def exact_tie(a, b, c):
    """Prove sqrt sums cancel within rational square classes."""
    coeff = Counter()
    for paths, sign in ((a, 1), (b, 1), (c, -1)):
        for r in paths:
            if r == 0:
                continue
            for q in coeff:
                w = math.isqrt(q * r)
                if w * w == q * r:  # sqrt(r) = (w/q) * sqrt(q)
                    coeff[q] += sign * Fraction(w, q)
                    break
            else:
                coeff[r] = sign
    return not any(coeff.values())


def pooled(strokes, binary):
    data = sorted((bounds(s), s) for s in strokes)
    width = max(hi - lo for (lo, hi), _ in data)
    payload = f"{len(data)} {width}\n" + "".join(f"{b[0]}\n" for b, _ in data)
    result = subprocess.run(
        [binary.resolve()], input=payload, text=True, capture_output=True, check=True
    )
    lines = result.stdout.splitlines()
    bad, units, fractions = lines.pop().split()
    for line in lines:
        i, j, k = map(int, line.split())
        if not exact_tie(data[i][1], data[j][1], data[k][1]):
            raise ArithmeticError(f"Unresolved pooled boundary {i}, {j}, {k}")
    bad = int(bad)
    n = math.comb(len(data), 3)
    return rounded(
        {
            "strokes": len(data),
            "triples": n,
            "passed": n - bad,
            "failed": bad,
            "exact_equalities": len(lines),
            "pass_rate": (n - bad) / n,
            "max_interval_ticks": width,
            "mean_threshold_units": float(units) / S / bad if bad else None,
            "mean_threshold_fraction": float(fractions) / bad if bad else None,
        }
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphics", type=Path)
    parser.add_argument("binary", type=Path)
    args = parser.parse_args()
    paths = (segments(p) for _, glyph in corpus(args.graphics) for p in glyph)
    print(json.dumps(pooled(paths, args.binary), indent=2))
