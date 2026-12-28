# Two humanoids, one tray: when should the giver let go?

**[Watch the narrated MP4 (3:10, 1080p)](https://github.com/rbajaj5/neural-hanzi/releases/download/tray-handoff-v1/two_humanoids_queue_aware_tray_handoff.mp4)** ·
[English captions](delivery/two_humanoids_queue_aware_tray_handoff.srt) ·
[All release files](https://github.com/rbajaj5/neural-hanzi/releases/tag/tray-handoff-v1)

The blue robot asks the green robot to take a loaded tray. No confirmation
comes back. Has the receiver missed the handles, or is the message just late?
The giver sees the same silence in both situations.

[![At 1:51, the timeout giver on the left has let go. On the right, both robots still support the tray while confirmation is in transit.](delivery/offline_check.jpg)](https://github.com/rbajaj5/neural-hanzi/releases/download/tray-handoff-v1/two_humanoids_queue_aware_tray_handoff.mp4)

**Start at 1:34 for the waiting cost.** In this replay both receivers commit to
support at 3.84 s of simulated time. The timeout giver releases at 4.30 s;
the queue-aware giver waits until 5.92 s. That is **1.62 s extra in the
pictured run** and **1.63 s on average** across the four matched seeds.

| Video time | What to watch |
|---|---|
| 0:30 | Normal handoff: both givers release after confirmation. |
| 0:54 | Late command: the left tray falls; the right giver waits and transfers it. |
| 1:34 | Late receipt: green already has the tray. Compare the two hold timers. |
| 2:03 | Missed grasp: the right giver keeps the load, but the handoff fails. |
| 2:31 | Outcomes across all trials, followed by model limits. |

## Matched results

Four seeds per condition (62400–62403), each replayed under both policies:
**16 paired comparisons, 32 simulated episodes**. The movie uses seed 62400.
Each cell below is **timeout / queue-aware**. Hold time starts at the request,
stops at release, and is capped at the end of the 10 s episode.

| Condition | Drops | Completed transfers | Aborts | Mean hold (s) |
|---|---:|---:|---:|---:|
| Normal delivery | 0 / 0 | 4 / 4 | 0 / 0 | 1.43 / 1.43 |
| Grasp command delayed by 2.6 s | 4 / 0 | 0 / 4 | 0 / 0 | 1.80 / 4.03 |
| Support receipt delayed by 2.0 s | 0 / 0 | 4 / 4 | 0 / 0 | 1.80 / 3.43 |
| Receiver aims 10 cm too high | 4 / 0 | 0 / 0 | 0 / 4 | 1.80 / 7.50 |
| **Total events in 16 trials per policy** | **8 / 0** | **8 / 12** | **0 / 4** | |

**A timeout is a reason to investigate, not evidence that a handoff happened.**
In the late-command trials, waiting prevented an unsupported release. When only
the receipt was late, waiting bought no additional completions. When the
receiver missed, waiting preserved the load but could not finish the job.
These are deliberately selected stress cases, not estimates of field failure rates.

## How the comparison works

Both policies use the same low-level control logic, initial state, message-delay
draws and tray disturbances for a given seed and condition. The request goes
out at 2.50 s. The receiver checks alignment at both handles and then checks
support stability for 0.30 s before sending a task-specific commitment.

- **Timeout:** release on a matching receipt or after 1.80 s, whichever comes first.
- **Queue-aware:** release only on a matching receipt. After 6 s without one,
  abort the transfer and retain the load. Aborting does not release the grips.

The screen shows the receiver's physical state and the giver's information
side by side. The giver's release decision cannot read the receiver's true
grip state. A drop is recorded if the tray center or either payload center
falls below 0.65 m. Completion requires release, a latched receiver, a final
tray height above 0.85 m, both payloads retained and no recorded drop.

**Engineering interpretation:** 工作记忆 (working memory) here includes the
unresolved task ID and the responsibility to keep supporting the load.
For coding agents, the analogous question is whether a previous claim holder
can still write after reassignment. A second agent might prepare a patch in
isolation while the system checks ownership before accepting a shared change.
That is a proposed software analogy, not a measured result on coding agents.
Compare the [drone experiment](../drone_fleet/README.md), where a missing
command-acceptance acknowledgment is distinct from a support commitment here.

## Evidence and limits

The [episode log](evidence/summary.json), [paired inputs](evidence/inputs.json),
[state audit](evidence/audit.json), [frame records](evidence/frames.json.gz)
and [raw trajectories](https://github.com/rbajaj5/neural-hanzi/releases/download/tray-handoff-v1/trajectories.npz)
cover all 32 worlds. [Movie validation](delivery/film_validation.json) and
the [frame map](delivery/frame_map.json.gz) connect the replay to the logs.
Hold timers use simulation time, not wall-clock video time. The renderer
reuses the previous view for subpixel pose jitter; the map records drawn
and sampled frame indices separately.

MuJoCo Warp integrated the two articulated G1 models, free tray and two
payloads on an RTX 5070 Ti Laptop GPU. Bases are fixed, robot collisions
are disabled, and wrist constraints substitute for finger contact. The
receiver is assumed to keep its support commitment once established. This
does not validate walking, grasp friction, post-confirmation grip loss or
hardware safety. The four random perturbations per condition are small.
Development runs used a different seed (61400); an early pilot missed even
normal grasps due to arm sag. Both policies here use gravity compensation.

The [render and H.264 encode](delivery/render.json) took **177.60 s**;
[audio and subtitle muxing](delivery/mux.json) took **2.22 s**. These exclude
simulation, speech synthesis, setup and validation. OpenGL replay and CPU
encoding are separate from GPU physics.

<details>
<summary>Reproduce or audit the run</summary>

From this directory, use the versions in [the recorded run](evidence/summary.json)
for MuJoCo, NumPy, SciPy, MuJoCo Warp and Warp. The simulation requires CUDA.
For movie checks install FFmpeg and ffprobe. The original renderer uses
Windows Segoe UI, OpenGL and Pillow; online speech synthesis uses edge-tts.

1. Place the pinned [Menagerie G1 directory](https://github.com/google-deepmind/mujoco_menagerie/tree/f3b6013629c7b94f8ee93fd977b161fa8350f9bc/unitree_g1)
   at `models/unitree_g1/` including its assets. See the [hash manifest](model_manifest.json)
   and [Unitree license](UNITREE_LICENSE.txt).
2. Place the release's `trajectories.npz` in `evidence/` and the MP4 in
   `delivery/` without renaming them. The public scene uses a relative mesh path.
3. Run the following with assertions enabled:

```sh
python -m unittest -v test_protocol
python audit.py
python check_film.py
```

For a new CUDA run, use a new directory. Identical input tapes do not imply
bitwise-identical GPU contact solutions.

```sh
python run.py --out run_outputs/replication --seeds 4 --seed-start 62400
python audit.py --run run_outputs/replication
```

The [protocol](protocol.py), [physical model](physical.py), [runner](run.py)
and [configuration](config.json) are archived with the [original source
snapshot](evidence/source/). The original [movie generator](make_video.py)
reads its scene as a string: run it from `evidence/` to resolve the relative
mesh path. Use a separate working copy for regeneration because delivery
files are overwritten. The commands are `python ../make_video.py prepare`,
then `speech`, `render` and `mux` in place of `prepare`. A new synthesis may
change the voice timing and output hashes.

</details>
