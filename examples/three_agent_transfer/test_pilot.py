"""Offline controls and the frozen pilot. No competition files or GPU needed."""

import csv
import json
import unittest
import wave
from copy import deepcopy

from protocol import N, plan
from score import ARMS, HERE, TRACE, paired, read_trace, validate, vote
from voices import NUM, SCRIPTS


class PilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.calls = read_trace(HERE / TRACE)
        stub = ("", ("",) * 4, "", "")
        cls.dev = {f"d{i:03}": stub for i in range(1, 4)}
        cls.test = {f"t{i:03}": stub for i in range(1, N + 1)}

    def test_sharing(self):
        by_id = {r["id"]: r for r in self.calls}
        validate(self.calls, self.dev, self.test, False)
        self.assertEqual(len(by_id), 676)
        for k in self.test:
            for v in "BC":
                rows = [by_id[f"{k}-{a}-{v}"] for a in ARMS]
                self.assertEqual(len({r["seed"] for r in rows}), 1)
                self.assertEqual(
                    [r["parents"] for r in rows],
                    [[], [k + "-independent-A"], ["lesson"]],
                )
                self.assertEqual(len({r["prompt_sha256"] for r in rows}), 3)

    def test_detect_leak(self):
        bad = deepcopy(self.calls)
        dst = next(r for r in bad if r["stage"] == "transfer")
        dst["parents"] = ["t001-independent-A"]
        with self.assertRaises(ValueError):
            validate(bad, self.dev, self.test, False)

    def test_hidden_label_invariance(self):
        # Changing test gold with the slate fixed must not change any inference.
        answers = {r["id"]: r["response"] for r in self.calls}
        different = {k: (" ", ("a", "b", "c", "d"), "A", "B") for k in self.test}
        other = {k: (q, p, "D", "C") for k, (q, p, _, _) in different.items()}
        self.assertEqual(
            list(plan(self.dev, different, answers)),
            list(plan(self.dev, other, answers)),
        )

    def test_pairs(self):
        self.assertIsNone(vote("ABC"))
        self.assertEqual(vote("CAC"), "C")
        self.assertEqual(paired([0] * 10, [1] * 10)["bootstrap95_pp"], [100.0, 100.0])
        diff = paired([0, 1] * 20, [1, 0] * 20)
        low, high = diff["bootstrap95_pp"]
        self.assertLess(low, 0)
        self.assertGreater(high, 0)
        self.assertEqual(diff["mcnemar_two_sided_p"], 1.0)

    def test_same_twenty(self):
        rows = list(csv.DictReader((HERE / "votes.csv").read_text().splitlines()))
        sets = [
            {
                r["case"]
                for r in rows
                if r["arm"] == a and r["unanimous"] == "1" and r["outcome"] == "wrong"
            }
            for a in ARMS
        ]
        self.assertEqual(len(set.intersection(*sets)), 20)
        self.assertEqual(len(set.union(*sets)), 20)

    def test_spoken_turns(self):
        turns = json.loads((HERE / "dialogue.json").read_bytes())["turns"]
        with wave.open(str(HERE / "bangla.wav")) as wav:
            self.assertEqual(wav.getparams()[:3], (1, 2, 16000))
            for i, row in enumerate(turns):
                self.assertEqual(wav.tell(), row["offset_samples"])
                self.assertEqual(
                    row["script"], SCRIPTS[i].format(NUM["ABCD".index(row["option"])])
                )
                self.assertTrue(row["heard"])
                self.assertEqual(
                    len(wav.readframes(row["pcm_samples"])), row["pcm_samples"] * 2
                )
                self.assertEqual(wav.readframes(5600), bytes(11200))
            self.assertEqual(wav.tell(), wav.getnframes())


if __name__ == "__main__":
    unittest.main()
