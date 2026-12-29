"""Checks against the released text fixtures and numerical tables, no weights required."""

import csv
import json
import unicodedata
import unittest
from dataclasses import replace

from cases import ALT, FORMS, ROOT, base
from experiment_v2 import cache_audit, load, replay, report, score
from syntax import audit
from verify import Message, action, cached, meaning


def table(name):
    with (ROOT / name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


class Semantics(unittest.TestCase):
    def test_composition(self):
        for f in FORMS:
            tag = f["id"]
            for j, mask in enumerate([1, 2, 4, 8, 6, 9]):
                src = base.sentence(f, j)
                self.assertEqual(meaning(tag, unicodedata.normalize("NFD", src)), mask)
                self.assertEqual(meaning(tag, src + "?"), 0)
                if j < 4:
                    short = ALT[tag]["short"][j]
                    self.assertEqual(meaning(tag, short), 0)
                    self.assertEqual(meaning(tag, short, True), mask)
            # Combinations outside the generated pair table.
            self.assertEqual(meaning(tag, ALT[tag]["give"][0] + " " + f["stop"][1]), 9)
            self.assertEqual(meaning(tag, f["give"][0] + " " + f["give"][0]), 0)
            for phrase in (f["give"][1], f["stop"][0]):
                self.assertEqual(action(meaning(tag, f["give"][0] + " " + phrase)), -1)

    def test_abstain(self):
        for s in [
            "请给我牛奶。",
            "请给他水。",
            "请给我水。请给我茶。请不要给我水。",
            "请给我水",
            "",
        ]:
            self.assertEqual(action(meaning("zh-Hans", s, True)), -1)

    def test_invalidation(self):
        m = Message(17, 2, "zh-Hans", "请给我水。", "请给我水。")
        cache = {}

        def fresh(msg):
            return len(cache)

        self.assertEqual(cached(cache, m, fresh), 0)
        self.assertEqual(cached(cache, m, fresh), 0)
        for key, value in (
            ("version", 3),
            ("order", 18),
            ("tag", "ko-Kore"),
            ("source", "别给我水。"),
            ("received", "别给我水。"),
        ):
            self.assertNotEqual(cached(cache, replace(m, **{key: value}), fresh), 0)
        self.assertNotEqual(cached(cache, m, fresh, rule="v2"), 0)

    def test_tables(self):
        rows = load()
        score(rows, "cpu")
        self.assertEqual(len(rows), 306)
        for r in rows:
            self.assertEqual(r["session"], r["equivalent"])
            if r["kind"] == "drop_negation":
                self.assertEqual(r["roles"], 0)
        for data, name in ((report(rows), "scores.csv"), (rows, "decisions.csv")):
            self.assertEqual(
                [{k: str(v) for k, v in r.items()} for r in data], table(name)
            )
        self.assertEqual(audit(), json.loads((ROOT / "syntax.json").read_text()))
        self.assertEqual(
            cache_audit(rows), json.loads((ROOT / "run.json").read_text())["cache"]
        )

    def test_replay(self):
        import torch

        torch.set_num_threads(2)
        rows = load()
        score(rows, "cpu")
        actual = replay(rows, "cpu")
        self.assertEqual(len(actual), 3240)
        for a, b in zip(actual, table("replay.csv"), strict=True):
            self.assertEqual({k: str(v) for k, v in a.items()}, b)
            if (
                a["policy"] == "confirmed"
                and a["gate"] == "session"
                and a["channel"] == "jitter"
            ):
                self.assertEqual(
                    a["after_cancel"], 956 if a["stress"] == "common_fault" else 0
                )


if __name__ == "__main__":
    unittest.main()
