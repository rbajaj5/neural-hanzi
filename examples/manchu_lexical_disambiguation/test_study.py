import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from evaluate import load, summarize
from freeze import main as check_freeze
from protocol import FAMILY, NOTE, inputs, pack, validate
from review import worksheet


class Study(unittest.TestCase):
    def test_freeze(self):
        check_freeze(True)

    def test_prompts(self):
        primary, assisted = inputs("primary"), inputs("assisted")
        self.assertTrue(all(NOTE not in r["prompt"] for r in primary))
        self.assertTrue(all(NOTE in r["prompt"] for r in assisted))
        self.assertTrue(
            {r["passage"] for r in assisted} < {r["passage"] for r in primary}
        )
        self.assertEqual(len(primary), 32)
        self.assertEqual(len(assisted), 3)
        for r in primary:
            self.assertNotIn(r["id"], r["prompt"])
            if "[[...]]" in r["passage"]:
                self.assertIsNone(FAMILY.search(r["passage"]))

    def test_leaks(self):
        for p in [
            "[[...]] joligan",
            "[[...]] jooligan",
            "[[joligan]] 贖",
            "[[joligan]] ransom",
            "Qing [[joligan]]",
            "[[joligan]] SUTRA",
        ]:
            with self.assertRaises(ValueError):
                validate(pack(p, False), False)
        primary = inputs("primary")
        for r in [
            pack("[[joligan]]", True),
            dict(primary[0], group="sutra"),
            dict(primary[0], prompt="J " + primary[0]["prompt"]),
        ]:
            with self.assertRaises(ValueError):
                validate(r, False)
        # Even an innocuous change that passes the lexical checks fails the hash.
        real = Path.read_text

        def altered(path, *args, **kwargs):
            result = real(path, *args, **kwargs)
            return (
                result.replace("Tere", "Ere")
                if path.name == "primary.jsonl"
                else result
            )

        with patch.object(Path, "read_text", altered), self.assertRaises(ValueError):
            inputs("primary")

    def test_review(self):
        for arm in ("primary", "assisted"):
            for row in worksheet("runs", arm).splitlines():
                self.assertEqual(set(json.loads(row)), {"number", "answer"})
        with (
            patch("evaluate.digest", return_value="different"),
            self.assertRaises(ValueError),
        ):
            load(Path("runs"), Path("scoring"))

    def test_summary(self):
        rows = load(Path("runs"), Path("scoring"))
        summary = summarize(rows)
        self.assertEqual(
            json.loads(Path("results/summary.json").read_text("utf8")), summary
        )
        groups = [r["group"] for r in rows.values() if r["endpoint"]]
        self.assertCountEqual(groups, ["sutra", "code", "lexicon"])
        for method in summary["sense"].values():
            self.assertEqual(
                sum(map(sum, (v.values() for v in method["confusion"].values()))), 3
            )
        self.assertEqual(summary["sense"]["majority"]["correct"], 2)
        self.assertEqual(summary["sense"]["lookup"]["correct"], 0)
        self.assertEqual(summary["sense"]["blind"]["correct"], 0)
        self.assertEqual(summary["paired"]["aid"]["family"]["delta"], 3)
        self.assertEqual(summary["paired"]["aid"]["match"]["delta"], 0)
        self.assertEqual(summary["groups"]["_gap"]["pos_ok"], [0, 0])
        for x, y in summary["paired"]["E4"]["pairs"]:
            self.assertEqual(rows[x]["group"], rows[y]["group"])
            self.assertGreater(rows[y]["tokens"], rows[x]["tokens"])

    def test_category_does_not_depend_on_gloss(self):
        sys.path.insert(0, str(Path("../semantic_queue").resolve()))
        from syntax import reductions

        # Toy constituent types only: no claim of parsing an attested sentence.
        lex = {"joligan": "N", "jooligan": "N", "predicate": ("\\", "S", "N")}
        analyses = {
            reading: reductions((lex["joligan"], lex["predicate"]))
            for reading in ("expiation", "commutation")
        }
        self.assertEqual(analyses["expiation"], {"S"})
        self.assertEqual(analyses["commutation"], {"S"})
        self.assertFalse(reductions(("N", "N")))


if __name__ == "__main__":
    unittest.main()
