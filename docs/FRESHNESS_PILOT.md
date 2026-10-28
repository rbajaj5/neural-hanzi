# Freshness Is Not Ownership

## What Ran

Fresh seeds 48300 and 48301, 16 quadrotors, four landing pads, 100 s per world.
Maximum accepted observation age was 0.12 or 0.60 s. Each configuration included
timely delivery, lost acceptance receipts, and lost receipts plus a persistent
telemetry outage. Timeout-only and queue-aware arms used identical exogenous
tapes and the same bounded-thrust flight controller. Total: 24 CUDA physics
worlds, with 5001 logged states per world. No new learned policy was trained.

The runner declared its configurations and endpoints before simulation; this
was a debugging/sensitivity pilot, not externally preregistered confirmation.
The originally declared secondary timing endpoints were mean first-grant time
and last-finish time. Restricted initial waiting time was added during analysis
to avoid excluding never-granted tasks, and is a post-hoc descriptive metric.

## Results and Mechanism

[The calculated table](../results/freshness_pilot_20261028/README.md) retains
every seed and condition, including these qualifications:

- Timely delivery: both policies completed all 16 tasks, without pad conflicts,
  at either threshold. Restricting freshness did not expose a difference here.
- Lost receipts with telemetry continuing: queue-aware completed 16 tasks in
  every pilot episode, with no pad conflicts. Timeout-only had pad conflicts
  in all episodes, completing 4 tasks at 0.12 s and 11/13 tasks at 0.60 s.
  The stricter threshold did not fix this failure and completion was worse.
- Persistent telemetry outage: at 0.60 s, timeout-only completed zero tasks and
  had conflicts in both seeds; queue-aware completed four without conflicts.
  At 0.12 s, both completed four without conflicts. Twelve tasks remained
  waiting in both arms. The safety endpoint alone hides the availability cost.

The retained seed-48300 outage log explains the threshold interaction. At
1.32 s, the timeout arm releases its four original owners. Its latest observation
was produced at 0.98 s, so it is 0.34 s old. The 0.60 s rule accepts that clear-pad
observation and grants four additional approach commands while the previous
ones remain in flight. The 0.12 s rule rejects the same observation and issues
no new grants. The queue-aware arm retains the unresolved owners at both
thresholds. A recent empty pad is not evidence that nobody is already authorized
to approach it. Conversely, an age gate can sometimes prevent a conflicting
grant without preserving ownership, by blocking all progress.

This observed outage mechanism follows the event ledger and timestamps. The
different completion counts in the lost-receipt condition also depend on physical
contact trajectories after altered grant timing; this pilot does not establish a
monotonic relationship between freshness thresholds and damage or throughput.

## Validation and Scope

Both cases passed trajectory-hash checks, finite-state and quaternion checks,
motor bounds, contact/constraint overflow checks, matched-input checks, endpoint
recomputation, queue ownership checks, and analytic CUDA hover/freefall checks.
Each case also passed the timely-arm agreement check. See the retained
`validation.json` files for tolerances and numerical residuals.

GPU: NVIDIA GeForce RTX 5070 Ti Laptop GPU. Backend: MuJoCo Warp CUDA, with CPU
coordination and recording. The combined runner took 306.20 s; per-case simulation
and recording took 56.63 and 78.53 s, with setup/compilation 64.88 and 61.39 s.
Those components do not sum to the total because validation and output work
also consume time. No new video was rendered for this pilot.

Only two seeds per cell were used. No confidence interval, continuous-time
collision guarantee, energy feasibility, hardware validation, new formal theorem
or general superiority claim follows. Contacts use a simplified rigid-body model.
Events sampled at 20 ms can miss between-sample geometry. The old eight-seed study
is not pooled into this pilot. All worlds have raw trajectories; detailed
message/frame logs cover only the first seed at each threshold.

The next useful experiment is a failure-aware handoff or reservation task with
bounded fallback resources, not a cosmetic relabeling of these drones as people
or cars. See the [RAG-grounded experiment queue](SIMULATION_IDEAS.md).
