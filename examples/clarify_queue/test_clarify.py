import csv
import unittest

import numpy as np
import torch

import clarify as q


class TestClarify(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.text = q.compile_text("cpu")
        cls.data = q.base.tape()

    def scenario(self, row, kind=0, lag=1, policy="ask_once", second=(1, 0)):
        t = torch.tensor([[row]])
        replies = torch.tensor([[[lag, kind]], [second]])
        result = q.evaluate(t, self.text, replies, policy)
        self.assertTrue(torch.equal(result, result[:1].expand_as(result)))
        return result[0, 0, 0].tolist()

    def test_cutoff_and_confirmation(self):
        row = [2, 0, 2, 9, 13, 11, 2, 0]
        self.assertEqual(self.scenario(row, lag=7)[:5], [0, 20, 2, 1, 1])
        row[4] = 14
        self.assertEqual(self.scenario(row, lag=7)[:5], [-1, 99, 0, 1, 0])
        row[5] = 99
        self.assertEqual(self.scenario(row)[:5], [-1, 99, 0, 0, 0])

    def test_late_original_wins_tie(self):
        # Missing final text at tick 12; the original switch arrives at 15.
        row = [1, 0, 4, 7, 15, 8, 2, 2]
        self.assertEqual(self.scenario(row, lag=3)[:5], [2, 15, 2, 1, 0])
        self.assertEqual(self.scenario(row, lag=2)[:5], [2, 14, 2, 1, 1])
        row[4] = 12
        self.assertEqual(self.scenario(row)[:5], [2, 12, 2, 0, 0])

    def test_faults_and_bound(self):
        row = [2, 0, 2, 7, 8, 8, 2, 0]
        for fault in (1, 2, 4, 5):
            self.assertEqual(self.scenario(row, kind=fault)[0], -1)
            checked = self.scenario(row, kind=fault, policy="ask_twice")
            self.assertEqual(checked[:5], [0, 16 if fault == 1 else 10, 2, 2, 2])
        self.assertEqual(
            self.scenario(row, kind=1, policy="ask_twice", second=(1, 1))[:5],
            [-1, 99, 0, 2, 0],
        )
        self.assertEqual(self.scenario(row, kind=2, policy="trust_any")[0], 1)
        self.assertEqual(self.scenario(row, kind=4, policy="identity_only")[0], 1)
        self.assertEqual(self.scenario(row, policy="echo_once")[0], -1)
        # A reply from a different order is rejected even with the exact same intent.
        orders = torch.tensor([[row, row]])
        faults = torch.tensor([[[1, 3], [1, 0]], [[1, 0], [1, 0]]])
        self.assertEqual(
            q.evaluate(orders, self.text, faults, "ask_once")[0, 0, :, 0].tolist(),
            [-1, 0],
        )

    def test_blind_to_truth_and_mode(self):
        replies = torch.tensor(q.reply_tape(q.SEED, q.base.N))
        orders = torch.tensor(self.data)
        hidden = orders.clone()
        hidden[:, :, [0, 7]] = -9
        for p in q.POLICIES:
            self.assertTrue(
                torch.equal(
                    q.evaluate(orders, self.text, replies, p),
                    q.evaluate(hidden, self.text, replies, p),
                )
            )

    def test_tables(self):
        def check(name, rows):
            with (q.ROOT / name).open(encoding="utf8") as f:
                for old, new in zip(csv.DictReader(f), rows, strict=True):
                    self.assertEqual(old, {k: str(v) for k, v in new.items()})

        seeds = range(q.SEED, q.SEED + q.TRIALS)
        runs = q.run_batch(self.data, "cpu", seeds)
        check("ledger.csv", q.ledger(self.data, runs[0]))
        check(
            "sensitivity.csv",
            [
                row
                for s, run in zip(seeds, runs, strict=True)
                for row in q.summarize(self.data, run, s)
            ],
        )
        check(
            "by_form.csv",
            [
                {"tag": f["id"], **row}
                for f in q.FORMS
                for row in q.summarize(self.data, runs[0], q.SEED)
            ],
        )
        check("grace.csv", q.grace_sweep(self.data, "cpu", seeds))
        check("replies.csv", q.words())
        np.testing.assert_array_equal(runs[0, 0, 1, 466, :3], [-1, 99, 0])
        np.testing.assert_array_equal(runs[0, 4, 1, 466, :5], [0, 19, 2, 2, 2])


if __name__ == "__main__":
    unittest.main()
