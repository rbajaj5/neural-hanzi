"""Audit the paired Manchu replay without loading a GPU or either checkpoint."""

import json
import unittest
from pathlib import Path

from evaluate import load, summarize
from infer_larger import REV, SETTINGS, SHA, STUDY, chat
from protocol import digest, inputs, sha
from review import records, worksheet

ROOT = Path("larger")


class LargerReplay(unittest.TestCase):
    def test_same_inputs_and_complete_generations(self):
        for arm in ("primary", "assisted"):
            folder = ROOT / "runs" / arm
            meta = json.loads((folder / "manifest.json").read_text("utf8"))
            self.assertEqual(meta["revision"], REV)
            self.assertEqual(meta["sha256"], SHA)
            self.assertEqual(meta["study_hash"], STUDY)
            self.assertEqual(meta["runner_hash"], digest("infer_larger.py"))
            self.assertEqual(meta["design_hash"], digest(ROOT / "DESIGN.md"))
            self.assertEqual(meta["settings"], SETTINGS)
            self.assertIn("41/41 layers to GPU", meta["offload"])
            self.assertEqual(
                worksheet(ROOT / "runs", arm),
                (folder / "review.jsonl").read_text("utf8"),
            )
            original = {r["id"]: r for r in records("runs", arm)}
            replay = {r["id"]: r for r in records(ROOT / "runs", arm)}
            self.assertEqual(original.keys(), replay.keys())
            for probe in inputs(arm):
                key = probe["id"]
                row = replay[key]
                self.assertEqual(row["prompt_hash"], sha(chat(probe["prompt"])))
                self.assertFalse(row["truncated"])
                self.assertEqual(row["stop"], "eos")
                self.assertEqual(row["target_ids"], original[key]["target_ids"])

    def test_paired_endpoints(self):
        rows = load(ROOT / "runs", ROOT / "scoring")
        on_disk = json.loads((ROOT / "results/summary.json").read_text("utf8"))
        self.assertEqual(summarize(rows), on_disk)
        earlier = load(Path("runs"), Path("scoring"))
        self.assertEqual(rows.keys(), earlier.keys())
        metrics = ("family", "pos_ok", "morph_ok", "match")
        for arm, blind4, blind14 in (
            ("primary", [0, 0, 0, 0], [0, 2, 1, 0]),
            ("assisted", [3, 2, 0, 0], [3, 2, 0, 0]),
        ):
            for data, expected in ((earlier, blind4), (rows, blind14)):
                trio = [
                    data[pair[int(arm == "assisted")]]
                    for pair in on_disk["paired"]["aid"]["pairs"]
                ]
                self.assertTrue(all(r["arm"] == arm for r in trio))
                self.assertCountEqual(
                    [r["group"] for r in trio], ["sutra", "code", "lexicon"]
                )
                self.assertEqual([sum(r[k] for r in trio) for k in metrics], expected)
        answers = records(ROOT / "runs", "assisted")
        self.assertEqual(
            sum("no uncertainty" in r["answer"].lower() for r in answers), 3
        )
