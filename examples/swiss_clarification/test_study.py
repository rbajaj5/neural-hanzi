"""Regression checks without downloading the private working copy of the data."""

import csv
import json
import unittest
from pathlib import Path

import numpy as np
import torch

import queue_study as study
from retrieve import train_folds, vote

ROOT = Path(__file__).resolve().parent


class CheckStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.output = json.loads((ROOT / "results.json").read_text())

    def test_data_separation(self):
        items = list(range(1139))
        outside = []
        for key, fold, train, test in train_folds({"train": items, "val": [-1]}):
            self.assertFalse(set(train) & set(test))
            if key == "cv":
                outside.extend(test)
        self.assertEqual(sorted(outside), items)

    def test_exact_contributions(self):
        with (ROOT / "counts.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 1149 * 2 * 4)
        self.assertEqual(
            len(
                {
                    (r["split"], r["fold"], r["row"], r["backend"], r["scope"])
                    for r in rows
                }
            ),
            len(rows),
        )
        for r in rows:
            self.assertTrue(
                0 <= int(r["hits"]) <= int(r["reachable"]) <= int(r["gold"])
            )
            self.assertLessEqual(int(r["predicted"]), 30)
            self.assertAlmostEqual(
                float(r["f1"]),
                2 * int(r["hits"]) / (int(r["gold"]) + int(r["predicted"])),
            )
        for split in ("cv", "val"):
            for backend in ("tfidf", "hybrid"):
                groups = study.read_counts(split, backend)
                old = self.output[split + "_" + backend]
                for key, group in groups.items():
                    self.assertAlmostEqual(
                        np.mean([float(r["f1"]) for r in group]), old["mean_f1"][key]
                    )
                report = study.summarize(groups, "cpu")
                for policy in study.ARMS:
                    for key, v in report["arms"][policy].items():
                        np.testing.assert_allclose(
                            v, old["arms"][policy][key], atol=1e-10
                        )
                self.assertAlmostEqual(
                    report["arms"]["ideal_reply"]["f1"],
                    report["arms"]["context_CH"]["f1"],
                )

    def test_reply_identity(self):
        # A stale or misaddressed Swiss reply fails even though the country matches.
        event = torch.tensor([[[[4, k, 1, 2] for k in range(6)], [[4, 0, 1, 2]] * 6]])
        arms = study.policies(event)
        self.assertEqual(arms["verified_once"][0].tolist(), [[1, -1, -1, -1, -1, -1]])
        self.assertEqual(arms["verified_retry"][0].tolist(), [[1] * 6])
        self.assertEqual(arms["any_reply"][0].tolist(), [[1, -1, 1, 1, 2, -1]])
        self.assertEqual(arms["any_reply"][3].tolist(), [[0, 0, 1, 1, 0, 0]])

    def test_timeout(self):
        event = torch.tensor(
            [[[[7, 1, 1, 2], [7, 1, 1, 2]], [[5, 0, 1, 2], [6, 0, 1, 2]]]]
        )
        arms = study.policies(event)
        self.assertEqual(arms["verified_retry"][0].tolist(), [[1, -1]])
        self.assertEqual(arms["fallback_CH"][0].tolist(), [[1, 1]])
        self.assertEqual(arms["verified_retry"][2].tolist(), [[12, 12]])

    def test_top_votes(self):
        sim = torch.tensor([[0.4, 0.7, 0.009]])
        y = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 0.0, 0.0]])
        idx, val = vote(sim, y)
        self.assertEqual(idx.tolist(), [[2, 1, 0]])
        np.testing.assert_allclose(val.numpy(), [[1.1, 0.7, 0.4]], rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
