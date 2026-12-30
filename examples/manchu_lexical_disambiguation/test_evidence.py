import json
import unittest

from evidence_queue import decide, replay
from verify_context import ROOT, gate


class Evidence(unittest.TestCase):
    def test_quote_not_a_gloss(self):
        passage = "[[joolibure]] erun"
        for text, expected in [
            ("ABSTAIN | Not enough context", "abstain"),
            ("SUPPORT | joolibure | This just repeats the target", "invalid citation"),
            ("SUPPORT | run | Part of a word only", "invalid citation"),
            ("SUPPORT | jooligan | A different word entirely here", "invalid citation"),
            ("SUPPORT | erun | It names the modified penalty", "support"),
            ("SUPPORT | erun | Indeed", "malformed"),
        ]:
            self.assertEqual(gate(passage, text, "eos"), expected)
            self.assertEqual(gate(passage, text, "limit"), "truncated")

    def test_stale_approval_synthetic(self):
        current = ("heading", 2)
        stale = (30, ("heading", 1), "support")
        events = [stale, (120, current, "abstain")]
        self.assertEqual(decide("unbound", current, events), ("play", 30))
        self.assertEqual(decide("queue", current, events), ("abstain", 120))
        self.assertEqual(decide("queue", current, [stale]), ("defer", 300))
        self.assertEqual(decide("timer", current, [stale]), ("play", 300))
        for t, action in [(300, "play"), (301, "defer")]:
            self.assertEqual(
                decide("queue", current, [(t, current, "support")]), (action, 300)
            )

    def test_video_and_ledger(self):
        responses = json.loads((ROOT / "responses.json").read_text("utf8"))["responses"]
        self.assertEqual(len(responses), 12)
        self.assertTrue(all(x["decision"] == "abstain" for x in responses))
        data = replay()
        self.assertEqual(data, json.loads((ROOT / "replay.json").read_text("utf8")))
        self.assertEqual(len(data["trials"]), 192)
        for counts in data["counts"].values():
            self.assertEqual(counts["timer"], {"play": 6, "abstain": 6, "mean_ms": 210})
            self.assertEqual(
                counts["queue"], {"defer": 6, "abstain": 6, "mean_ms": 210}
            )
            self.assertEqual(counts["unbound"], {"defer": 12, "mean_ms": 300})
            self.assertEqual(counts["immediate"], {"play": 12, "mean_ms": 0})
