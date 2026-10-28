# Checkpoint: Neural Hanzi Companion, 2026-10-28

## Purpose and Boundaries

Separate public teaching repository by Ravi Bajaj, inspired by Vu Hung Nguyen's
Neural Hanzi series. Not an official publication, collaboration or endorsement.
Working memory is the translation of 工作记忆; active task state is our
engineering interpretation. Preserve the inherited video and research evidence.

## Completed

- Selected source/evidence import from the original 16-drone CUDA fleet study.
- Root video/glossary/correction/attribution pages and pinned asset downloader.
- Original video and trajectory hashes verified in this checkout.
- Nine inherited controller/protocol unit tests passed.
- Four tooling tests passed, including corrupted asset rejection, matched
  configuration fields, overwrite refusal and censored waiting-time accounting.
- All 41 imported files match the original bytes. The video re-audit passed
  all 4,742 frame links, 12 audio cues and six encoded-image comparisons.
- Queried the local class RAG keyword index (6,572 chunks), checked relevant
  paper passages, and linked public primary sources in `docs/SIMULATION_IDEAS.md`.
- Six scoped experiment designs, including humanoid handoffs, shared elevators,
  autonomous-taxi road reservations, water budgets and charger contention.
- Added a bounded freshness pilot with separate output directories, matched
  inputs, explicit failure status and no CPU fallback for physics.

## Current Run

`run_outputs/freshness_20261028`: two fresh seeds (48300-48301), two freshness
limits (0.12 and 0.60 s), three message conditions and two policies. Total:
24 physics worlds, each with 16 quadrotors and four pads. This is an exploratory
pilot, not preregistered confirmation. Check `manifest.json` before any rerun;
the runner refuses to overwrite an existing directory.

The run completed and both cases validated. Total runner time: 306.20 s.
Public evidence is in `results/freshness_pilot_20261028`; interpretation is in
`docs/FRESHNESS_PILOT.md`. All 24 worlds have raw trajectories; detailed frame
logs cover only seed 48300. The original eight-seed evidence remains separate.

The pilot does not uniformly favor stricter freshness. Lost-ACK timeout episodes
completed 4/16 at 0.12 s versus 11/16 and 13/16 at 0.60 s; all had conflicts.
Queue-aware completed 16/16 without observed conflicts. During the outage,
0.12 s freshness also prevented timeout-arm conflicts, but both arms completed
only four tasks. Do not hide the waiting cost or the small sample size.

## Resume Commands

From this repository, with the installed physics environment active:

```powershell
python scripts/assets.py verify
python -m unittest discover -s scripts -p test_tools.py -v
cd examples/drone_fleet
python -m unittest validate.ControllerTests test_protocol -v
cd ../..
Get-Content run_outputs/freshness_20261028/manifest.json
Get-Content run_outputs/freshness_20261028/freshness_0120ms/step_0.log -Tail 10
```

For a new bounded run, use a genuinely new directory:

```powershell
python scripts/run_freshness_pilot.py --out run_outputs/freshness_NEW
```

For an interrupted run, inspect `manifest.json` and each case's log. Do not run
`simulate.py` over a completed `evidence/summary.json`. A finished simulation
can be checked with `python validate.py --out evidence` from its case directory.
Failed runs remain labeled failed until their cause is understood.

The existing local physics environment is the sibling `.venv-laundry-gpu`;
the voice environment is `.venv-gardening-voice`. Dependencies are declared
under `examples/drone_fleet/requirements-*.txt`. RAG retrieval requires the
separate existing `aate` environment and a trusted local index; it is not needed
to reproduce physics or video. The RAG corpus is not in this repository.

## Publication and Pending Work

- Pilot complete and audited; no simulation process remains running.
- Public repository/release publication is the remaining handoff step.
- Implement proposed humanoid/car cases individually; they are not existing
  physics results and must not be presented as Waymo validations.
- No ongoing scheduler or unbounded GPU job has been started.

Do not publish private RAG passages, credentials, private messages or local
artifacts outside the selected experiment. Large media/trajectory files belong
in pinned releases, not ordinary Git commits.
