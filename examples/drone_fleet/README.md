# GPU Drone Fleet: Reproduction Guide

This is a selected, byte-preserving import of the completed 16-drone experiment.
See the root README for translation correction, attribution and outcome table.

## Inspect the Existing Evidence

- `evidence_v2/config` is represented by `source/config.json` and the effective
  `config` field in `summary.json`.
- `evidence_v2/summary.json`: per-episode results, inputs, device and source hashes.
- `evidence_v2/aggregates.json`: eight matched seeds per condition/policy.
- `neural_hanzi/lesson.json`: six terms and narration, preserved as recorded.
- `neural_hanzi/delivery/frame_manifest.json`: every encoded frame's source state.
- `neural_hanzi/delivery/validation.json`: original media audit, not a new test.

The video shows selected windows of seed 45300: lost receipts 0-52 s, timely
messages 0-14 s and 70-100 s, and telemetry outage 0-32 s. It is not all seeds
or every recorded state. Close-up and overview use the same state index.

## Environments

Use Python 3.11. Install `requirements-physics.txt` and
`requirements-render.txt` in a dedicated environment. CUDA is required to run
new physics; the simulator refuses silent CPU substitution. Replaying saved
states uses MuJoCo/OpenGL, not fresh CUDA integration. FFmpeg and ffprobe must
be on PATH. The original renderer uses Windows fonts; matching typography on
other operating systems requires a documented font substitution.

Install `requirements-voice.txt` in a separate voice environment. `speech.py`
uses online synthetic speech; only the public script is sent. It does not clone
a person's voice. Service changes can change timing and audio bytes.

From the repository root:

```powershell
python scripts/assets.py fetch
python scripts/assets.py verify
cd examples/drone_fleet
python -m unittest validate.ControllerTests test_protocol -v
python validate.py --out evidence_v2
cd neural_hanzi
python verify.py
python render.py --preview
```

To synthesize narration and rerender, use `python speech.py` in the voice
environment, then `python render.py` and `python verify.py` in the rendering
environment. Regeneration overwrites local lesson media/timing; work in a copy
to preserve the imported release records. Do not call new TTS output bit-identical.

## Fresh Physics Experiments

Use `scripts/run_freshness_pilot.py` from the repository root. It creates a new
output directory, copies the three required source files and changes only the
declared configuration. It refuses to overwrite an existing run. This is a
bounded sensitivity pilot, not a new humanoid or road-vehicle simulator.

```powershell
python scripts/run_freshness_pilot.py --out run_outputs/freshness_20261028
```

Run the copied validator as described in the pilot's manifest. Preserve raw
trajectories locally. Only audited summaries should be promoted into public
findings. Do not pool fresh seeds with the inherited eight-seed study silently.
