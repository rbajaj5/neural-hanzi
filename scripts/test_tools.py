"""Focused checks for the new runner and asset verification helpers."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import assets
import run_freshness_pilot as pilot
from summarize_pilot import waiting_metrics
from collect_videos import copy_verified, sha256, candidates, is_finished


class ToolTests(unittest.TestCase):
    def test_video_copy_is_idempotent_and_does_not_overwrite(self):
        test_root = pilot.ROOT / "build" / "tests"
        test_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=test_root) as folder:
            source, dest = Path(folder) / "source.mp4", Path(folder) / "dest.mp4"
            source.write_bytes(b"test fixture, not a real video")
            digest = sha256(source)
            copy_verified(source, dest, digest)
            copy_verified(source, dest, digest)
            self.assertEqual(sha256(dest), digest)
            dest.write_bytes(b"keep this")
            with self.assertRaises(FileExistsError):
                copy_verified(source, dest, digest)
            self.assertEqual(dest.read_bytes(), b"keep this")

    def test_collector_skips_intermediates_and_cache_trees(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / ".warp-cache").mkdir()
            (root / ".warp-cache" / "ignore.mp4").touch()
            (root / "movie.mp4").touch()
            self.assertEqual(list(candidates(root)), [root / "movie.mp4"])
            self.assertFalse(is_finished(root / "movie_silent.mp4"))
            self.assertFalse(is_finished(root / "build" / "movie.mp4"))

    def test_waiting_counts_never_granted_tasks(self):
        row = {"completed": 1, "events": [
            {"event": "GRANT", "drone": 0, "t": 2.0},
            {"event": "FINISH", "drone": 0, "t": 20.0}]}
        result = waiting_metrics(row, 2, 100.0)
        self.assertEqual(result["never_granted"], 1)
        self.assertEqual(result["mean_first_grant_s"], 2.0)
        self.assertEqual(result["restricted_mean_initial_wait_s"], 51.0)
        self.assertIsNone(result["all_tasks_finish_s"])
    def test_asset_integrity_rejects_corruption(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "asset.bin"
            path.write_bytes(b"abc")
            digest = hashlib.sha256(b"abc").hexdigest()
            assets.verify(path, 3, digest)
            path.write_bytes(b"abd")
            with self.assertRaises(ValueError):
                assets.verify(path, 3, digest)
            with self.assertRaises(ValueError):
                assets.verify(path, 4, digest)

    def test_matched_configs_change_only_declared_fields(self):
        configs = pilot.make_configs(48300, 2)
        source = json.loads((pilot.SOURCE / "config.json").read_text())
        for config in configs:
            changed = {k for k in source if source[k] != config[k]}
            self.assertLessEqual(changed, {"seed_start", "seed_count", "freshness_s"})
        self.assertEqual({k for k in configs[0] if configs[0][k] != configs[1][k]}, {"freshness_s"})
        self.assertEqual([c["freshness_s"] for c in configs], [0.12, 0.6])

    def test_runner_refuses_existing_output_before_physics(self):
        with tempfile.TemporaryDirectory() as folder:
            sentinel = Path(folder) / "keep.txt"
            sentinel.write_text("preserve", encoding="utf-8")
            result = subprocess.run([sys.executable, str(Path(pilot.__file__)), "--out", folder],
                                    capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(sentinel.read_text(), "preserve")
            self.assertEqual(len(list(Path(folder).iterdir())), 1)


if __name__ == "__main__":
    unittest.main()
