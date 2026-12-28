"""Verify the movie, audio, replay mapping, and evidence of the late-receipt tradeoff."""
import gzip
import hashlib
import json
import subprocess

import numpy as np

from make_video import FPS, NAME, OUT, RUN


def check():
    film = OUT / (NAME + ".mp4")
    timeline = json.loads((OUT / "timeline.json").read_text())
    mapping = json.loads(gzip.decompress((OUT / "frame_map.json.gz").read_bytes()))
    logs = json.loads(gzip.decompress((RUN / "frames.json.gz").read_bytes()))
    evidence = json.loads((RUN / "summary.json").read_text())
    sha = hashlib.sha256(film.read_bytes()).hexdigest()
    assert sha == json.loads((OUT / "mux.json").read_text())["sha256"]
    assert hashlib.sha256((RUN / "trajectories.npz").read_bytes()).hexdigest() == evidence["trajectory_sha256"]
    with np.load(RUN / "trajectories.npz") as z:
        poses = z["qpos"]
    probe = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-count_frames", "-show_streams", "-of", "json", str(film)
    ]))
    streams = {s["codec_type"]: s for s in probe["streams"]}
    video = streams["video"]
    assert (video["width"], video["height"], video["r_frame_rate"]) == (1920, 1080, f"{FPS}/1")
    assert video["codec_name"] == "h264" and streams["audio"]["codec_name"] == "aac"
    assert streams["subtitle"]["codec_name"] == "mov_text"
    assert abs(float(streams["audio"]["duration"]) - timeline["duration_s"]) < .05
    assert int(video["nb_read_frames"]) == len(mapping) == round(FPS * timeline["duration_s"])
    audio = np.frombuffer(subprocess.check_output([
        "ffmpeg", "-v", "error", "-xerror", "-i", str(film), "-map", "0:a:0", "-ar", "16000",
        "-ac", "1", "-f", "f32le", "-"
    ]), dtype="<f4")
    levels = {}
    for cue in timeline["cues"]:
        part = audio[round(16000*cue["audio_start"]):round(16000*cue["audio_end"])]
        rms = np.sqrt(np.mean(part**2))
        assert rms > .003, cue["id"]
        levels[cue["id"]] = round(float(20*np.log10(rms)), 2)
    assert set(levels) == {f["chapter"] for f in mapping}
    held = {}
    for policy in ["timeout", "queue_aware"]:
        delays = [r["release_s"]-evidence["config"]["command_issue_s"] for r in evidence["episodes"]
                  if r["profile"]=="late_receipt" and r["policy"]==policy]
        held[policy] = round(float(np.mean(delays)), 3)
    states = set()
    max_delta = 0.
    for i, f in enumerate(mapping):
        assert f["video_frame"] == i and f["video_t_s"] == i/FPS
        k = f["physics_frame"]
        pair = [logs[j] for j in f["worlds"]]
        assert pair[0]["profile"] == pair[1]["profile"]
        assert pair[0]["seed"] == pair[1]["seed"] == f["seed"]
        assert [r["policy"] for r in pair] == ["timeout", "queue_aware"]
        for w, shown in zip(f["worlds"], f["drawn_frames"], strict=True):
            delta = float(np.max(np.abs(poses[k,w]-poses[shown,w])))
            max_delta = max(max_delta, delta)
            assert delta < .00045
        if f["chapter"] in ("receipt1","receipt2"):
            frames = [r["frames"][k] for r in pair]
            if all(r["receiver_grip"] for r in frames):
                states.add(tuple(r["giver_grip"] for r in frames))
    assert {(True,True),(False,True),(False,False)} <= states
    report = dict(sha256=sha, frames_decoded=len(mapping), duration_s=timeline["duration_s"],
                  narration_dbfs_by_cue=levels, late_receipt_mean_hold_s=held,
                  late_receipt_extra_s=round(held["queue_aware"]-held["timeout"],3),
                  late_receipt_phases_verified=True, max_display_pose_component_delta=max_delta)
    (OUT / "film_validation.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    check()
