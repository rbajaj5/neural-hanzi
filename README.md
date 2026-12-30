# Neural Hanzi | Chinese Engineering Terms in Action

An independent simulation companion by **Ravi Bajaj**, inspired by
[Vu Hung Nguyen's Neural Hanzi / 每日AI中文 series](https://www.linkedin.com/in/nguyenvuhung/).
This repository is not the official newsletter and does not imply collaboration,
affiliation, or endorsement. It turns selected engineering vocabulary into
inspectable examples of multi-agent coordination and queue-aware autonomy.

## Should we play this translation?

[![Can Qwen justify its reading of historical Manchu?](examples/manchu_lexical_disambiguation/verification/cover.png)](https://github.com/rbajaj5/neural-hanzi/releases/download/manchu-evidence-v3/manchu-evidence.mp4)

**[Watch the narrated MP4 (2:17)](https://github.com/rbajaj5/neural-hanzi/releases/download/manchu-evidence-v3/manchu-evidence.mp4)**
· [Claims, GPU replies and playback schedules](examples/manchu_lexical_disambiguation/verification/README.md)
· [Captions](examples/manchu_lexical_disambiguation/verification/manchu-evidence.srt)

Qwen3-14B had to quote surrounding Manchu and justify its reading or abstain.
**It abstained on all 12 claims**, including the three confident errors and
all three supported controls. At **0:47**, compare two opposite readings of
the same legal heading. At **1:18**, watch a refusal arrive too late.

On four simulated delivery schedules per assisted mistake, a timer played
**6/12** errors. The queue played **0/12**, but also **0/12** supported
readings. No approval arrived, so this does not show that matching revision
IDs improved the result. GPU: RTX 5070 Ti Laptop. Video render and mux:
30.23 s, excluding inference, typesetting and speech synthesis.

### Did a larger Qwen read Manchu better?

**[Watch the narrated comparison (2:35)](https://github.com/rbajaj5/neural-hanzi/releases/download/manchu-comparison-v2/manchu-4b-vs-14b.mp4)**
· [Passages, model answers and results](examples/manchu_lexical_disambiguation/larger/README.md)
· [Captions](examples/manchu_lexical_disambiguation/larger/manchu-4b-vs-14b.srt)

**Better at identifying nouns, not at explaining these passages.** Without
hints, Qwen3-14B recognized two nouns that 4B missed. With dictionary hints,
both found the word family in **3/3** passages but explained the specific
meaning in **0/3**. At **1:14**, listen for what “ransom” leaves out of the
silver inspection. At **2:00**, compare the larger model's claims of certainty.

Three historical contexts, provisional readings. The 14B replay used Q4_K_M
on an RTX 5070 Ti Laptop GPU. More than size changed between models.
Video render and mux: **42.63 s**, excluding inference, typesetting and speech synthesis.

### Original study: What does redemption mean? Qwen reads historical Manchu

**[Watch the narrated MP4 (2:28)](https://github.com/rbajaj5/neural-hanzi/releases/download/manchu-in-context-v1/manchu-in-context.mp4)**
· [Experiment and reproduction](examples/manchu_lexical_disambiguation/README.md)
· [English captions](examples/manchu_lexical_disambiguation/manchu-in-context.srt)

At **0:29**, the Diamond Sutra describes clearing past wrongdoing. At **0:48**,
the Great Qing Code describes paying to commute a punishment. Compare Qwen3-4B's
answers to those passages and a dictionary example about silver. Giving the
model a glossary improved broad word-family matches from **0/3 to 3/3**.
Specific contextual matches stayed at **0/3**. This is a pilot with provisional
ratings, not 35 independent historical passages.

[Results and plots](examples/manchu_lexical_disambiguation/RESULTS.md)
· [Manchu witnesses and scan locations](examples/manchu_lexical_disambiguation/SOURCES.md)
· [Blind answers](examples/manchu_lexical_disambiguation/runs/primary/review.jsonl)
· [Assisted answers](examples/manchu_lexical_disambiguation/runs/assisted/review.jsonl)

GPU inference on an RTX 5070 Ti Laptop GPU. CPU render and mux: 36.72 s,
excluding speech synthesis and typesetting.

## Three replies, one mistake?

[![Three replies, one mistake?](examples/three_jurisdictions/cover.png)](https://github.com/rbajaj5/neural-hanzi/releases/download/jurisdiction-triples-v1/three-jurisdictions.mp4)

**[Watch the narrated MP4 (3:38)](https://github.com/rbajaj5/neural-hanzi/releases/download/jurisdiction-triples-v1/three-jurisdictions.mp4)**
· [Study, results and reproduction](examples/three_jurisdictions/README.md)
· [Cube symmetries and proof](examples/three_jurisdictions/CUBE.md)
· [Captions](examples/three_jurisdictions/three-jurisdictions.srt)

We searched real Swiss, German and Dutch constitutional texts on the GPU.
With independent simulated replies, two matching votes out of three cut
wrong-country routing from **7.67% to 0.89%** compared with one checked reply.
Voting left **22.99%** unresolved. One retry instead found more target articles
(49.50% vs 45.74%), but picked the wrong country more often (9.11%).
When the three replies copied one source, voting changed **zero decisions**.

At **2:03**, a cube puzzle shows why matching totals can hide different outcomes.
The questions and replies are experimental, not a validation of legal advice.
CPU render and mux: 44.87 s, excluding voice synthesis and experiments.

## Which jurisdiction? Testing clarification on Swiss legal citations

[![Watch Which jurisdiction?](examples/swiss_clarification/cover.png)](https://github.com/rbajaj5/neural-hanzi/releases/download/swiss-clarification-v1/which-jurisdiction.mp4)

**[Watch the narrated MP4 (3:09)](https://github.com/rbajaj5/neural-hanzi/releases/download/swiss-clarification-v1/which-jurisdiction.mp4)**
· [Study and reproduction](examples/swiss_clarification/README.md)
· [Captions](examples/swiss_clarification/which-jurisdiction.srt)
· [Measured scores](examples/swiss_clarification/results.json)

**澄清问题 · clarification question.** Should a search agent ask which country's
law applies when its collection already specifies Switzerland?

On the ten labeled Kaggle validation questions, adding “Switzerland” gave
the hybrid retriever one extra citation match. **Germany and the Netherlands
tied that score** in the same Swiss index. In five-fold cross-validation
on 1,139 training questions, hybrid macro F1 changed from 0.04085 to 0.03987.
Asking did not beat supplying the known scope automatically.

Across 256 simulated reply schedules, a verified retry raised coverage from
67.9% to 86.9%. The questions and citation labels came from Kaggle; the replies
were simulated. No competition submission. RTX 5070 Ti Laptop GPU retrieval
and queue replay. CPU render and mux: 51.30 s, excluding synthesis and experiments.

## Ask before pouring

[![Watch Ask before pouring](examples/clarify_queue/cover.png)](https://github.com/rbajaj5/neural-hanzi/releases/download/clarify-queue-v1/ask-before-pouring.mp4)

**[Watch the narrated MP4 (3:26)](https://github.com/rbajaj5/neural-hanzi/releases/download/clarify-queue-v1/ask-before-pouring.mp4)**
· [Experiment, limits and replay](examples/clarify_queue/README.md)
· [English captions](examples/clarify_queue/ask-before-pouring.srt)
· [Follow order 466](examples/clarify_queue/ledger.csv)

**澄清 (chéngqīng) · clarification.** What should an agent do when an
instruction loses the word “don't”? Ask for a fresh restatement, then check
the order ID, final version and meaning before acting.

In the same 4,096 simulated orders per writing form, **1,201** remained
unresolved without asking, **429** after one verified question and **301**
with one retry allowed. The retry policy confirmed 786 cancellations and
served 114 additional drinks, with no erroneous pours observed. It asked
2,136 questions. Trusting any readable reply instead led to 199 pours after
cancellation in the one-question control.

Seven languages, nine writing forms, synthetic text replies and matched delays.
RTX 5070 Ti Laptop GPU replay. English narration. CPU render and mux: 51.71 s,
excluding simulation and voice synthesis.

## Same order? A missing negation at the drinks counter

[![Watch Same order? A missing negation at the drinks counter](examples/semantic_queue/cover.png)](https://github.com/rbajaj5/neural-hanzi/releases/download/semantic-queue-v1/same-order.mp4)

**[Watch the narrated MP4 (3:47)](https://github.com/rbajaj5/neural-hanzi/releases/download/semantic-queue-v1/same-order.mp4)**
· [Experiment, results and reproduction](examples/semantic_queue/README.md)
· [English captions](examples/semantic_queue/same-order.srt)
· [All 306 comparisons](examples/semantic_queue/decisions.csv)

**请不要给我水。** and **别给我水。** both mean “Don't give me water.”
**请给我水。** asks for it. All three sentences parse. Which should a robot act on?

Across seven languages and nine writing forms, Qwen3-4B missed 8 of 36
lost negations. A narrow rule checked each drink and its polarity against
a trusted order. It caught all 36 and accepted 72 of 108 valid variations.
A follow-up rule for a known single customer accepted the remaining 36.
These were hand-built examples, not an evaluation on unseen language.

In a stress test with all cancellations corrupted, checking both meaning
and final version cut pours after cancellation from **956 to 0** per form.
Correct live service held at **2,895 of 3,072**, but unresolved orders rose
from **245 to 1,201**. Corrupt both copies and the benefit disappears.

Synthetic text and matched queues on an RTX 5070 Ti Laptop GPU. English
narration. CPU render and mux: 54.89 s, excluding synthesis and experiments.

## Tea or water? When a correction arrives first

[![Play the narrated film: Tea or water?](examples/script_queue/cover.png)](https://github.com/rbajaj5/neural-hanzi/releases/download/tea-or-water-v1/tea-or-water.mp4)

**[Watch the narrated MP4 (3:04)](https://github.com/rbajaj5/neural-hanzi/releases/download/tea-or-water-v1/tea-or-water.mp4)**
· [Sentences and results](examples/script_queue/README.md)
· [English captions](examples/script_queue/tea-or-water.srt)
· [Replay the experiment](examples/script_queue/METHODS.md)

**请给我水。** Give me water. **请不要给我水。请给我茶。** Do not give me water. Give me tea.
What happens when the correction arrives before the original request?

We replayed 4,096 orders per condition in **seven languages and nine written forms**.
With delayed messages, waiting for the confirmed final version served 2,895 of
3,072 active orders correctly, versus 2,478 for last arrival. With a 25% chance
of losing the confirmation, correct service fell to 2,177. All four policies
failed a separate test that removed a negation without changing the version.

Synthetic, fixed-vocabulary protocol test, not a translation benchmark.
CUDA simulation on an RTX 5070 Ti Laptop GPU. English narration; 1080p render
and mux took 39.77 seconds on CPU, excluding speech generation and simulation.

## When does local sensing take over?

**[AEI population experiment](examples/aei_population/README.md)** ·
[Adoption curves](examples/aei_population/results/adoption.png) ·
[Results across 20 scenarios](examples/aei_population/results/summary.csv)

In a population of 240 simulated tray givers, the hybrid averaged 97.68%
adoption at baseline. With tenfold fewer independent false alarms, local
sensing averaged 95.48%, yet only 35.43% of robots kept using it throughout
the final 100 rounds. The experiment uses archived handoff times and a
hypothetical sensor model.

## Two Humanoids, One Tray

**交接确认 (jiāojiē quèrèn) · handoff confirmation.** When a receipt is late,
the giver cannot tell whether the other robot has a grip. The queue-aware
giver waits for a matching support receipt. If no confirmation arrives by
the deadline, the giver keeps the tray and the transfer remains incomplete.

[Release rule](examples/tray_handoff/protocol.py) ·
[Wrong-task and duplicate receipt tests](examples/tray_handoff/test_protocol.py) ·
[From handoffs to drone reservations](https://github.com/rbajaj5/delay-aware-runtime-assurance-lab/tree/main/case_studies/command_integrity)

**[Watch the handoff and explore the results](examples/tray_handoff/README.md)** ·
[Narrated MP4, 3:10](https://github.com/rbajaj5/neural-hanzi/releases/download/tray-handoff-v1/two_humanoids_queue_aware_tray_handoff.mp4)

[![At 1:51 the timeout giver has let go, while the queue-aware giver still holds the tray.](examples/tray_handoff/delivery/offline_check.jpg)](examples/tray_handoff/README.md)

Did the receiver miss the handles, or is the confirmation just late?
In this synthetic CUDA pilot, timeout release led to **8 drops in 16 trials**;
waiting for confirmation led to **0 in 16**, with four aborted transfers.
When only the receipt was delayed, both policies succeeded, but the queue-aware
giver held the tray **1.63 seconds longer on average** across four matched seeds.

## Watch: Six Memory Terms in Drone Landings

[![Synchronized landing close-ups and full-fleet views](examples/drone_fleet/neural_hanzi/delivery/preview_0.jpg)](https://github.com/rbajaj5/neural-hanzi/releases/download/lesson-01-2026-10-28/neural_hanzi_drone_landings.mp4)

**[Watch the narrated 3:10 MP4](https://github.com/rbajaj5/neural-hanzi/releases/download/lesson-01-2026-10-28/neural_hanzi_drone_landings.mp4)**
| [Captions](examples/drone_fleet/neural_hanzi/delivery/captions.srt)
| [Glossary](docs/GLOSSARY.md) | [Methods and reproduction](examples/drone_fleet/README.md)

Sixteen drones share four landing pads. Large matched landing close-ups show
timeout-based reservation release versus retaining an unresolved commitment.
Full-fleet overviews, measured trajectories and altitude histories remain
synchronized. English narration, Mandarin pronunciation, pinyin and captions
connect the vocabulary to the actions.

**Translation correction:** 工作记忆 means **working memory**. The existing
video's label **active task state** describes our engineering interpretation,
not a replacement translation. Vu Hung pointed out the established cognitive-
science translation in our public exchange; Ravi acknowledged the correction.
His wording does not establish that the term is restricted to cognitive science.
[Attribution and correction](docs/ATTRIBUTION.md).

| Chinese | Translation | Role in this example |
|---|---|---|
| 工作记忆 | Working memory | Active task state and outstanding commitments |
| 会话状态 | Session state | Task identity, current owner and progress |
| 团队记忆 | Team memory | Shared knowledge, distinguished from an exclusive reservation |
| 记忆片段 | Memory fragments | Stored information whose age and provenance still matter |
| 观测时效 | Observation freshness | Whether evidence is recent enough for a decision |
| 长期记忆 | Long-term memory | Reusable maps and procedures, not current permission to act |

**Production timing:** 511.62 s render/encode + 2.67 s audio/subtitle mux for
189.68 s of 1080p25 video. Core Ultra 9 275HX, 32 GiB RAM, Intel Graphics OpenGL
replay, CPU libx264. Original physics: MuJoCo Warp CUDA on an RTX 5070 Ti Laptop
GPU (12 GB). Timings exclude simulation, speech synthesis, setup, audio assembly
and validation. [Original measured record](examples/drone_fleet/neural_hanzi/delivery/timing.json).

## What the Experiment Shows

The inherited exploratory suite has **eight matched seeds per condition**, two
coordinators, and three message conditions: 48 physics worlds, not 48 independent
replicates of each comparison. The movie selects windows from seed 45300.

| Condition | Timeout: mean completed / 16 | Queue-aware: mean completed / 16 | Pad-conflict episodes, timeout / queue-aware |
|---|---:|---:|---|
| Timely messages | 16 | 16 | 0/8 / 0/8 |
| Lost acceptance receipts | 10 | 16 | 8/8 / 0/8 |
| Lost receipts and telemetry outage | 0 | 4 | 8/8 / 0/8 |

During the outage the queue-aware policy leaves twelve tasks waiting. It does
not solve the loss of observability. There is no battery model, indefinite-hover
guarantee, trained language-model controller, vendor-memory benchmark, or
hardware validation. Both policies share the same flight controller and tilt-
disarm rule. Contact outcomes are synthetic, not calibrated crash predictions.

The original drone results and movie are **unchanged imports**, not new results from
creating this repository. The earlier course study and other projects remain
in their original repositories. [Provenance](docs/PROVENANCE.md).

## Explore and Reproduce

For offline viewing, use the local [videos folder](videos/README.md).
`python scripts/collect_videos.py` gathers finished local project movies,
matching captions and a playlist without changing the original files.

### New: Freshness Sensitivity Pilot

**24 new CUDA physics worlds**, two matched seeds per cell, 16 drones per world.
The completed run took **306.20 s**, including compilation, simulation, recording
and validation. This is separate from the movie's original eight-seed evidence.

With lost receipts but continuing telemetry, queue-aware coordination completed
16/16 tasks in both seeds at both freshness thresholds (0.12 and 0.60 s), with
no observed pad conflicts. Timeout-only coordination had conflicts in both seeds:
4/16 completed at 0.12 s, versus 11/16 and 13/16 at 0.60 s.

During the telemetry outage, the stricter freshness threshold also prevented
observed conflicts in the timeout arm. Both arms then completed only 4/16 tasks
and left twelve waiting. Stricter freshness is not uniformly better, and a
reservation does not restore missing information. These are **two-seed synthetic
observations**, not robust population estimates or hardware evidence.

[Full paired results and raw trajectories](results/freshness_pilot_20261028/README.md)
| [Mechanism and limitations](docs/FRESHNESS_PILOT.md)

### Guides

- [Lesson glossary and engineering sources](docs/GLOSSARY.md)
- [Simulation, replay and validation instructions](examples/drone_fleet/README.md)
- [RAG-informed next experiments](docs/SIMULATION_IDEAS.md)
- [Repository checkpoint](CHECKPOINT.md)

```powershell
python scripts/assets.py verify
# Download a missing trajectory archive or video, verifying SHA-256:
python scripts/assets.py fetch
```

`verify` does not download or modify anything. Large assets are release files,
not Git objects. See the reproduction guide for dependencies and GPU checks.

## Contribution Policy

Keep standard translations separate from examples. Link primary engineering
documentation, state the modeled assumptions, preserve matched inputs, and
report waiting costs, null results and failures alongside improvements. Clearly
distinguish an implemented mechanism from an analogy or future experiment.

Code is MIT-licensed; retained upstream copyright is in [LICENSE](LICENSE).
Third-party articles, newsletter posts, product names and linked documentation
remain their owners' material. Their inclusion here does not relicense them.
