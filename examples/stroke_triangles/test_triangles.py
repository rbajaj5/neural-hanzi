import csv
import itertools
import json
import math
import random
import shutil
import subprocess
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

from pooled import exact_tie, pooled
from triangles import S, bite, bounds, corpus, segments, summarise

HERE = Path(__file__).resolve().parent


def example(*lengths):
    return bite(*[(n * S, n * S) for n in sorted(lengths)])


class TriangleTests(unittest.TestCase):
    def test_geometry(self):
        self.assertIsNone(example(5, 3, 4))
        self.assertIsNone(example(5, 5, 5))
        self.assertEqual(example(2, 3, 5), (0, 0, 1, 0.2))
        self.assertEqual(example(3, 4, 10), (3, 0.3, 4, 0.4))
        self.assertIsNone(example(3, 4, 6))
        self.assertIsNotNone(example(3, 4, 1))  # eating too much also fails

    def test_intervals(self):
        p = [(0, 0), (3, 0), (3, 4)]
        self.assertEqual(bounds(segments(p)), (7 * S, 7 * S))
        self.assertEqual(bounds(segments(p[::2])), (5 * S, 5 * S))
        self.assertEqual(bounds(segments([(Decimal("0.01"), 0), (1, 0)]))[0], 99 * S // 100)
        with self.assertRaises(ValueError):
            bounds(segments([(1, 1), (1, 1)]))
        with self.assertRaises(ArithmeticError):
            bite((S, S), (S, S), (2 * S - 1, 2 * S + 1))

    def test_sampling(self):
        # Glyph A has 1 failure in 1 trial. Glyph B has 1 failure in 4 trials.
        rows = [{"triples": 1, "passed": 0}, {"triples": 4, "passed": 3}]
        failures = [(2, 0.2, 3, 0.3, 1), (4, 0.4, 5, 0.5, 0.25)]
        g = summarise(rows, failures, True)
        t = summarise(rows, failures, False)
        self.assertEqual(g["pass_rate"], 3 / 8)
        self.assertEqual(t["pass_rate"], 3 / 5)
        self.assertAlmostEqual(g["mean_threshold_fraction"], 0.24)
        self.assertAlmostEqual(t["mean_threshold_fraction"], 0.30)

    def test_artifacts(self):
        result = json.loads((HERE / "results.json").read_text())
        with (HERE / "by_glyph.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len({r["glyph"] for r in rows}), result["eligible_glyphs"])
        self.assertTrue(all(math.comb(int(r["strokes"]), 3) == int(r["triples"]) for r in rows))
        for key in ("passed", "triples"):
            self.assertEqual(sum(int(r[key]) for r in rows), result[key])
        self.assertEqual(sum(int(r["chord_passed"]) for r in rows), result["chord"]["passed"])
        san = result["san"]
        a, b, c = san["pen_order"]
        self.assertTrue(c - 54 < a + b < c - 53)
        self.assertEqual(san["whole_bite_units"], 54)
        self.assertEqual(next(r["passed"] for r in rows if r["glyph"] == "三"), "0")

    def test_pooled_artifact(self):
        stats = json.loads((HERE / "pooled.json").read_text())
        self.assertEqual(math.comb(stats["strokes"], 3), stats["triples"])
        self.assertEqual(stats["failed"] + stats["passed"], stats["triples"])
        self.assertAlmostEqual(stats["passed"] / stats["triples"], stats["pass_rate"], places=9)
        self.assertEqual(stats["exact_equalities"], 847)

    def test_reject_unpinned_file(self):
        with self.assertRaises(ValueError):
            list(corpus(Path(__file__)))

    def test_symbolic_ties(self):
        self.assertTrue(exact_tie([2, 0], [8], [18]))
        self.assertTrue(exact_tie([3, 4], [12], [27, 1, 1]))
        self.assertFalse(exact_tie([2], [8], [19]))

    @unittest.skipUnless(shutil.which("c++"), "optional C++17 compiler missing")
    def test_pooled_against_enumeration(self):
        rng = random.Random(111)
        with tempfile.TemporaryDirectory() as folder:
            binary = Path(folder) / "sweep"
            subprocess.run(
                ["c++", "-std=c++17", "-O2", HERE / "pooled.cpp", "-o", binary], check=True
            )
            for trial in range(64):
                # Same ratio, either integer lengths or integer multiples of sqrt(2).
                r = 1 + trial % 2
                xs = sorted(rng.choices(range(1, 41), k=rng.randint(3, 40)))
                stats = pooled([(x * x * S * S * r,) for x in xs], binary)
                bad = [(c - a - b, c) for a, b, c in itertools.combinations(xs, 3) if a + b <= c]
                self.assertEqual(stats["failed"], len(bad))
                self.assertEqual(stats["exact_equalities"], sum(d == 0 for d, _ in bad))
                if bad:
                    self.assertAlmostEqual(
                        stats["mean_threshold_fraction"],
                        sum(d / c for d, c in bad) / len(bad),
                        places=8,
                    )
                    self.assertAlmostEqual(
                        stats["mean_threshold_units"],
                        math.sqrt(r) * sum(d for d, _ in bad) / len(bad),
                        places=8,
                    )


if __name__ == "__main__":
    unittest.main()
