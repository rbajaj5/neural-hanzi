# Queue-Aware Autonomy: A RAG-Grounded Experiment Queue

These are testable designs, not claims that queue awareness always wins.
Only the drone experiment and its separately labeled freshness pilot are
implemented here. Humanoid and car scenes below are proposed extensions.

## Evidence Used

On 2026-10-28 we queried the existing class RAG's 6,572 chunks using its local
keyword-ranking component. No embeddings, reranker, language-model call or
external inference service was used. Retrieved passages were checked in context;
the query for Simplex also retrieved the unrelated simplex optimization algorithm
in Reluplex. That hit was rejected as support for runtime assurance.

| Source | Passage checked | Design implication, not a transferred guarantee |
|---|---|---|
| [Desai et al., SOTER](https://arxiv.org/abs/1808.07921), local `Desai-2019-SOTER.pdf` | pp. 1-2: modular assurance, timing and communication, advanced/safe controller switching | Separate task allocation from local physical recovery. A reservation alone is not a collision-avoidance proof. |
| [Cano, Towards Responsible AI](https://arxiv.org/abs/2506.10192), local `Cano-2025-TowardsResponsibleAI.pdf` | pp. 49-50: old observations plus recent actions; p. 72: delay resilience; p. 84: driving simulator | Track issued-but-unresolved actions, not only received observations; measure the cost of conservative decisions. |
| [Yang et al., Plug in the Safety Chip](https://yzylmc.github.io/safety-chip/), local `Yang-2024-PlugInTheSafetyChip.pdf` | pp. 1, 6: temporal task constraints and rejecting incompatible tasks | Household actions need ordering constraints and physical completion evidence. Our examples do not implement or reproduce their LLM system. |

Public source links were checked against the authors' project pages/arXiv. Page
numbers above refer to local indexed copies. The RAG corpus and long excerpts
are not redistributed. `scripts/query_local_rag.py --rag-root YOUR_TRUSTED_RAG`
repeats the lexical searches if the existing `aate` environment is available.

## Six Distinct Experiments

| Priority and scene | What the coordinator must remember | Contrast and observable failure | Physical model and endpoints | Status |
|---|---|---|---|---|
| 1. Drone landing-pad freshness | Current pad owner, unresolved clearance, timestamp of clear-pad evidence | Tight versus loose observation-age thresholds under matched lost-ACK and outage inputs | Existing CUDA rigid-body quadrotors; completion, conflicts, separation and waiting | [Completed and validated pilot](FRESHNESS_PILOT.md); includes null and adverse effects |
| 2. Two humanoids passing a tray | Who still supports the tray and whether the receiver has actually secured it | Release on timeout versus release after verified support transfer; include failed grasp as well as delayed receipt | Articulated masses, contact forces and grip constraints; dropped-object episodes, impulses, transfer time and aborted handoffs | Proposed; not yet a grasp/locomotion result |
| 3. Humanoid teams sharing an elevator | Car/door state, occupancy and an outstanding enter/exit command | Reassigning doorway space after a missing receipt versus holding it until verified clear | Door articulation, collision geometry, payload and robot clearance; conflicting entry, successful trips, waiting and deadlock | Proposed; cannot assume holding a doorway is always safe |
| 4. Autonomous taxis sharing a narrow road | Accepted entry permits, direction and verified exit | Opposing permissions after an ACK timeout versus exclusive conflict-zone ownership | Road vehicle dynamics and stopping-distance checks; overlap, braking margin, delay and throughput | Proposed; inspired by fleet operations, not Waymo software or validation |
| 5. Gardening robots sharing water | Outstanding valve commands and committed water volume | Duplicate watering after a missing completion receipt versus idempotent task identity and reserved budget | Reuse gardening plant/robot assets only after auditing their interfaces; overwatering, unmet demand, conservation and wait time | Proposed; not a new result in this repository |
| 6. Delivery robots sharing chargers | Bay ownership, charging commitment and remaining energy | Conservative reservations prevent double booking but can strand a low-energy robot | Energy accounting, docking and travel constraints; double booking, reserve depletion, completed deliveries and starvation | Proposed counterexample to indefinite holding |

The terms are teaching aids: **working memory** is the standard translation of
工作记忆; active task state is its role here. Session state represents a task's
identity and lifecycle, team memory distributes relevant state, memory fragments
retain provenance, observation freshness bounds evidence age, and long-term
memory stores reusable procedures rather than present permission.

## Shared Experimental Contract

1. Keep the physical controller identical across coordination arms. Start with
   a reliable robot inside its declared operating envelope; do not add arbitrary
   internal joint delays just to force a difference.
2. Sample one exogenous tape per seed: sensor errors, network delivery, disturbances
   and exogenous failures. Replay that tape in every arm. Distinguish dropped
   commands from commands that execute but whose receipts are lost.
3. Compare timeout-only, timestamp-only, ownership-only and combined mechanisms
   when each has been implemented. The current inherited drone suite has only
   timeout-only and combined queue-aware arms, not all four.
4. Log command ID, owner, issue/delivery/execution/receipt times, state-observation
   time and evidence for release. Never use simulator ground truth as a controller
   observation unless that information is explicitly available in every arm.
5. Enforce physical constraints separately. A software fencing token does not
   instantly stop a moving robot; acknowledge cancellation and verify clearance,
   or use a validated expiration protocol with its timing assumptions stated.
6. Include timely-network controls, persistent outages, actual agent failures,
   near-capacity demand and finite fallback resources. Report blocking, false
   holds, starvation and throughput as well as avoided conflicts.
7. Use a few seeds to debug, then freeze model/thresholds and evaluate fresh seeds.
   Report paired seed effects and uncertainty. Do not pool exploration with
   confirmation or choose only the most dramatic movie.

## Showing the Mechanism

For each future movie, synchronize a close-up physical view, fleet overview and
message ledger. Mark the moment a timeout expires while a task is still executing.
Show both a successful intervention and its waiting cost. Distinguish an existing
rule-based controller from a learned or LLM-enabled one.

Advance one scenario at a time: implement, test, simulate, audit, then render.
GPU rigid-body integration, CPU coordination and video encoding are different
workloads and get separate timing records. A task-only prototype must be labeled
as such until its physical model exists. Do not produce a new video for a mere
change of labels or silently substitute one scene for another.

No public-road operation, live trading, military deployment or physical robot
operation is authorized by these simulation designs. No result certifies a
real-world system or establishes that an engineering memory product is safer.
