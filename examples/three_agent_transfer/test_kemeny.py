"""Run with python -m unittest test_kemeny in this directory."""

import unittest
from itertools import combinations, permutations, product

from kemeny import kemeny


class KemenyTests(unittest.TestCase):
    def test_cycle_has_no_preferred_first(self):
        self.assertEqual(kemeny(["ABCD", "BCAD", "CABD"]),
                         {"cost": 4, "winners": "ABC", "orders": 3})

    def test_multiple_suffixes_count_separately(self):
        self.assertEqual(kemeny(["ABCD", "ACDB", "ADBC"]),
                         {"cost": 4, "winners": "A", "orders": 3})

    def test_bad_ballots(self):
        invalid = [None, "ABCD", [], ["ABCD"] * 2, ["ABCD"] * 4]
        for last in ("AABC", "ABC", "ABCDE", "ABCE", "abcd", None, list("ABCD")):
            invalid.append(["ABCD", "ABCD", last])
        for ballots in invalid:
            with self.subTest(ballots=ballots), self.assertRaises(ValueError):
                kemeny(ballots)

    def test_all_13824_ordered_triples(self):
        # Independent exhaustive oracle: distance is the number of reversed
        # pairs. Cache all 24 x 24 distances, then score every possible order.
        orders = ["".join(p) for p in permutations("ABCD")]
        pairs = {p: set(combinations(p, 2)) for p in orders}
        distances = {p: [len(pairs[p] - pairs[q]) for q in orders] for p in orders}
        for ballots in product(orders, repeat=3):
            costs = [sum(ds) for ds in zip(*(distances[b] for b in ballots))]
            best = min(costs)
            opts = [p for p, c in zip(orders, costs) if c == best]
            firsts = "".join(sorted({p[0] for p in opts}))
            actual = kemeny(list(ballots))
            self.assertEqual(actual, {"cost": best, "winners": firsts,
                                      "orders": len(opts)}, ballots)
            # Includes every two-out-of-three first-place majority as well
            # as pairwise majority winners with fewer first-place votes.
            for x in "ABCD":
                if all(sum((x, y) in pairs[b] for b in ballots) >= 2
                       for y in "ABCD" if y != x):
                    self.assertEqual(actual["winners"], x, ballots)


if __name__ == "__main__":
    unittest.main()
