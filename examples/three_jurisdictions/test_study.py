"""Tests run from the public tables; no model or raw data required."""

import json
import unittest
from itertools import product

import torch

import blocks
import triples
from sources import ROOT, parse


class Study(unittest.TestCase):
    def test_source(self):
        self.assertEqual(
            parse("Art 1\n(1) Text.\n(2) More.\nArt 12a\nNext."),
            {"1": "Text. More.", "12a": "Next."},
        )
        self.assertEqual(parse("Artikel 2\n* 1. Test\n2. Two"), {"2": "Test Two"})
        with self.assertRaises(ValueError):
            parse("Art 1\nsomething\nArt 1")

    def test_labels_and_lookup(self):
        hits, _ = triples.cube("cpu")
        self.assertEqual(tuple(hits.shape), (30, 3, 3))
        rows = triples.read("rankings.csv")
        tasks = triples.read("tasks.csv")
        self.assertEqual(sum(r["pooled"] == r["target"] for r in rows), 21)
        self.assertEqual(sum(int(r["rank"]) <= 3 for r in rows), 72)
        self.assertEqual([int(r["rank"]) for r in rows[3:6]], [2] * 3)
        for i, r in enumerate(rows):
            c = triples.COUNTRIES[i % 3]
            self.assertEqual(r["target"], c + ":" + tasks[i // 6][c])
            self.assertEqual(int(hits[i // 3, i % 3, i % 3]), int(r["rank"] == "1"))
        self.assertEqual(hits.sum().item(), 54)

    def test_majority(self):
        x = list(product(range(-1, 3), repeat=3))
        ref = [
            blocks.ORDER.index(blocks.vote(tuple(blocks.ORDER[v + 1] for v in triple)))
            - 1
            for triple in x
        ]
        self.assertEqual(triples.majority(torch.tensor(x)).tolist(), ref)

    def test_bad_replies_and_deadline(self):
        text = torch.tensor([[[[2, 1, 2], [2, 0, 1], [2, 0, 1]]]])
        ids = torch.tensor([[[[0, 0, 0], [1, 1, 1], [1, 2, 2]]]])
        versions = torch.tensor([[[[1, 2, 2], [1, 2, 2], [2, 2, 2]]]])
        lags = torch.tensor([[[[7, 5, 1], [7, 6, 2], [5, 1, 2]]]])
        arms, _ = triples.route(text, lags, ids, versions)
        self.assertEqual(arms["bound_one"][0].flatten().tolist(), [-1] * 3)
        self.assertEqual(arms["bound_retry"][0].flatten().tolist(), [1, -1, 0])
        self.assertEqual(arms["bound_retry"][2].flatten().tolist(), [12, 12, 6])
        self.assertEqual(arms["triple"][0].flatten().tolist(), [-1] * 3)

    def test_shared_source(self):
        a, _ = triples.route(*triples.messages(30, "cpu", True))
        self.assertTrue(torch.equal(a["bound_one"][0], a["triple"][0]))
        self.assertTrue(torch.equal(a["bound_one"][0], a["bound_retry"][0]))

    def test_published_rows(self):
        saved = json.loads((ROOT / "results.json").read_text())["metrics"]
        cpu, hist = triples.run("cpu")
        self.assertEqual(
            [{k: str(v) for k, v in r.items()} for r in hist],
            triples.read("reply_tensor.csv"),
        )
        for policy, row in cpu.items():
            for key, value in row.items():
                torch.testing.assert_close(
                    saved[policy][key], value, rtol=0, atol=1e-10
                )

    def test_blocks(self):
        checks = json.loads((ROOT / "blocks.json").read_text())
        self.assertEqual(blocks.finite(), checks["binary_axes"])
        self.assertEqual(blocks.reply_slices(), checks["reply_order"])
        self.assertEqual(
            checks["binary_axes"]["corner_permutations"]["preserve_value"], 48
        )
        self.assertEqual(checks["binary_axes"]["histogram"], [2241, 3456, 864])
        self.assertEqual(checks["reply_order"]["independent"]["majority_changed"], 0)


if __name__ == "__main__":
    unittest.main()
