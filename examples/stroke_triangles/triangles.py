"""Exhaustive within-glyph triangle and shortest whole-unit bite experiment."""

import argparse
import csv
import hashlib
import json
import math
import statistics
from decimal import Decimal
from itertools import combinations, pairwise
from pathlib import Path
from typing import NamedTuple

REV = "00a40192cc20ebf7d44fcd2978fba3a72cee798a"
SHA256 = "a28c478b5178e98f67f510b2d52fde08a69dc664654ef43498253b9b764d46ee"
S = 10**15  # integer ticks per glyph unit


def coordinate(x):
    scaled = x * S
    if scaled != int(scaled):
        raise ValueError("coordinate outside the fixed-point grid")
    return int(scaled)


def segments(points):
    """Squared lengths in ticks, in pen order."""
    p = [(coordinate(x), coordinate(y)) for x, y in points]
    return tuple((x - u) ** 2 + (y - v) ** 2 for (x, y), (u, v) in pairwise(p))


def bounds(squares):
    """Outward rounding for the sum of square roots. No floating-point tests."""
    lo = hi = 0
    for n in squares:
        r = math.isqrt(n)
        lo += r
        hi += r + (r * r != n)
    if lo <= 0:
        raise ValueError("empty or zero-length stroke")
    return lo, hi


def corpus(path):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError(f"Expected graphics.txt from {REV}")
        stream.seek(0)
        seen = set()
        for line in stream:
            row = json.loads(line, parse_float=Decimal)
            char, paths = row["character"], row["medians"]
            if char in seen or not paths or len(paths) != len(row["strokes"]):
                raise ValueError(f"Invalid or duplicate glyph {char}")
            seen.add(char)
            yield char, paths


class Bite(NamedTuple):
    threshold_units: float
    threshold_fraction: float
    whole_bite_units: int
    whole_bite_fraction: float


def bite(a, b, c):
    """Input bounds sorted by lower endpoint. Return None on strict success."""
    (al, ah), (bl, bh), (cl, ch) = a, b, c
    if ch < al + bl and bh < al + cl and ah < bl + cl:
        return None
    low, high = cl - ah - bh, ch - al - bl
    if low < 0:
        raise ArithmeticError("unresolved triangle boundary")
    # Need c-a-b < x < c-|b-a|. Certify the smallest positive integer x.
    x = low // S + 1
    if x * S <= high or x * S >= cl - max(bh - al, ah - bl):
        raise ArithmeticError("cannot certify the smallest whole-unit bite")
    # Midpoint approximation for descriptive statistics only.
    return Bite((low + high) / (2 * S), (low + high) / (cl + ch), x, 2 * x * S / (cl + ch))


def summarise(rows, failures, glyph_first):
    """Assign weights to all triples before conditioning on failure."""
    count = sum(r["triples"] for r in rows)
    passed = sum(r["passed"] for r in rows)
    if glyph_first:
        rate = statistics.fmean(r["passed"] / r["triples"] for r in rows)
    else:
        rate = passed / count
    out = {"pass_rate": rate}
    if not failures:
        return out
    weights = [f[-1] for f in failures] if glyph_first else None
    for i, label in enumerate(Bite._fields):
        out["mean_" + label] = statistics.fmean((f[i] for f in failures), weights)
    return out


def quantiles(failures, group):
    """Weighted percentiles among failures, also the ordinary sample median."""
    if not failures:
        return
    for i, label in enumerate(("threshold_units", "threshold_fraction")):
        failures.sort(key=lambda f: f[i])
        half = len(failures) // 2
        mid = (failures[half][i] + failures[(len(failures) - 1) // 2][i]) / 2
        group["triple_first"]["median_" + label] = mid
        group["triple_first"]["p90_" + label] = failures[(9 * len(failures) - 1) // 10][i]
        total = math.fsum(f[-1] for f in failures)
        acc = 0.0
        key = "median_" + label
        for f in failures:
            acc += f[-1]
            if acc >= 0.5 * total and key not in group["glyph_first"]:
                group["glyph_first"][key] = f[i]
            if acc >= 0.9 * total:
                group["glyph_first"]["p90_" + label] = f[i]
                break


def study(path):
    rows, failures, three_failures = [], [], []
    glyphs = strokes = chord_passed = 0
    chord_rates = []
    for char, paths in corpus(path):
        glyphs += 1
        n = len(paths)
        strokes += n
        if n < 3:
            continue
        lengths = [bounds(segments(p)) for p in paths]
        chords = [bounds(segments([p[0], p[-1]])) for p in paths]
        total = math.comb(n, 3)
        # Final column stores the probability within this glyph.
        weight = 1 / total
        bad = []
        for triple in combinations(sorted(lengths), 3):
            result = bite(*triple)
            if result is not None:
                bad.append((*result, weight))
        failures.extend(bad)
        if n == 3:
            three_failures.extend(bad)
        alt = sum(bite(*t) is None for t in combinations(sorted(chords), 3))
        chord_passed += alt
        chord_rates.append(alt / total)
        rows.append(
            {
                "glyph": char,
                "strokes": n,
                "triples": total,
                "passed": total - len(bad),
                "mean_threshold_fraction": statistics.fmean(x[1] for x in bad) if bad else None,
                "mean_whole_bite_units": statistics.fmean(x[2] for x in bad) if bad else None,
                "chord_passed": alt,
            }
        )
        if char == "三":
            sides = [(l + h) / (2 * S) for l, h in lengths]
            a, b, c = sorted(sides)
            san = dict(
                pen_order=sides,
                upper_exclusive_units=c - abs(a - b),
                **Bite(*bad[0][:4])._asdict(),
            )
    stats = {
        "source_commit": REV,
        "sha256": SHA256,
        "glyphs": glyphs,
        "strokes": strokes,
        "eligible_glyphs": len(rows),
        "triples": sum(r["triples"] for r in rows),
        "passed": sum(r["passed"] for r in rows),
        "failed": len(failures),
        "san": san,
        "glyph_first": summarise(rows, failures, True),
        "triple_first": summarise(rows, failures, False),
    }
    quantiles(failures, stats)
    three = [r for r in rows if r["strokes"] == 3]
    stats["three_strokes"] = dict(
        glyphs=len(three),
        passed=len(three) - len(three_failures),
        **summarise(three, three_failures, False),
    )
    stats["chord"] = {
        "passed": chord_passed,
        "glyph_first_rate": statistics.fmean(chord_rates),
        "triple_first_rate": chord_passed / stats["triples"],
    }
    # The only non-ideographs in the pinned file are CJK Radicals Supplement symbols.
    ideos = [r for r in rows if not 0x2E80 <= ord(r["glyph"]) <= 0x2EFF]
    stats["without_radical_symbols"] = {
        "eligible_glyphs": len(ideos),
        "passed": sum(r["passed"] for r in ideos),
        "triples": sum(r["triples"] for r in ideos),
        "glyph_first_rate": statistics.fmean(r["passed"] / r["triples"] for r in ideos),
        "three_stroke_glyphs": len([r for r in ideos if r["strokes"] == 3]),
        "three_stroke_passed": sum(r["passed"] for r in ideos if r["strokes"] == 3),
    }
    return rows, stats


def rounded(obj):
    if isinstance(obj, dict):
        return {k: rounded(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return list(map(rounded, obj))
    return round(obj, 10) if isinstance(obj, float) else obj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphics", type=Path)
    parser.add_argument("--out", type=Path, default=Path("."))
    args = parser.parse_args()
    rows, stats = study(args.graphics)
    args.out.mkdir(exist_ok=True, parents=True)
    data = json.dumps(rounded(stats), indent=2, ensure_ascii=False) + "\n"
    (args.out / "results.json").write_text(data, encoding="utf-8")
    with (args.out / "by_glyph.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(map(rounded, rows))
    print(data, end="")


if __name__ == "__main__":
    main()
