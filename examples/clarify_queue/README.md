# Ask before pouring

[![Ask before pouring: watch the narrated replay](cover.png)](https://github.com/rbajaj5/neural-hanzi/releases/download/clarify-queue-v1/ask-before-pouring.mp4)

**[Watch the film (3:26)](https://github.com/rbajaj5/neural-hanzi/releases/download/clarify-queue-v1/ask-before-pouring.mp4)** · [Captions](ask-before-pouring.srt) · [Order ledger](ledger.csv) · [GPU run](run.json) · [Prior experiment](../semantic_queue/README.md)

What should an agent do after it detects a missing negation? We gave the simulated dispenser a new action:

> Please restate your final order, including what you do not want.

The customer restates an existing order, not a new edit. The dispenser checks the order ID, confirmed final version and meaning of the reply. If none qualifies by tick 20, it still does not pour.

## Matched comparison

Original **mixed** stress case, jitter channel, original seed 87729, reply seed 8125. Every cancellation is deliberately corrupted. Each writing form replays 4,096 independent one-customer orders: 3,072 live, 1,024 cancelled. Counts below are per form, not summed.

| Policy | Correct drinks | Confirmed cancellations | Wrong drink | After cancel | False cancel | Unresolved | Questions |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hold without asking | 2,895 | 0 | 0 | 0 | 0 | 1,201 | 0 |
| Ask once, verify | 2,999 | 668 | 0 | 0 | 0 | 429 | 1,764 |
| Ask, verify, allow one retry | 3,009 | 786 | 0 | 0 | 0 | 301 | 2,136 |
| Ask once, trust any readable reply | 2,998 | 668 | 22 | 199 | 4 | 205 | 1,764 |
| Ask once, check ID and version only | 2,997 | 668 | 15 | 88 | 0 | 328 | 1,764 |
| Request retransmission, verify | 2,999 | 0 | 0 | 0 | 0 | 1,097 | 1,764 |

**900 more orders resolved, not 900 extra drinks.** There were 786 verified cancellations and 114 additional correct pours. The 301 still open were 238 cancellations and 63 live requests. An incorrect commitment is counted as resolved, so a small backlog alone is not a safety measure.

The verified retry policy asked 1,764 first questions and 372 follow-ups. Some questions raced original messages that arrived later. There were 129 accepted second replies but only 128 *additional* resolutions versus one question: one overtook an original that would still have arrived in time. Replaying the damaged message instead of requesting a fresh restatement recovers some missing live instructions but does not repair the cancellation text.

### Order 466 at 0:24

In the [ledger](ledger.csv), tick 9 brings V1, asking for water. At 11 the register seals V2. At 13, V2 says **请给我水。** (please give me water), contradicting **请不要给我水。** (please do not give me water) in the register. At 18 the first reply repeats V1. Trusting it pours water. The verifying agent rejects it and asks again. **别给我水。** (do not give me water) arrives for this order and V2 at 19. The cancellation is acknowledged; the cup stays empty.

## Which assumptions matter?

- **Reply quality:** [16 matched reply schedules](sensitivity.csv), seeds 8125–8140, same original messages and delays. With one retry, jitter left 270–319 orders open (mean 292.44), with zero observed mistaken pours or false cancellations. These are ranges over simulated replies, not intervals for real speakers.
- **Timing:** [Grace sweep](grace.csv), exploratory. For missing messages, asking immediately instead of waiting four ticks reduced open orders from 301 to 207, at 3,158 rather than 2,136 questions. Waiting eight ticks reduced questions to 1,454 but left 446 open. Contradictions trigger an immediate question once eligible. These are points on a tradeoff, not a universal optimum.
- **Finality:** With the original 25% confirmation-loss channel, the same retry policy left 1,256 open versus 1,919 without asking, for seed 8125. The agent needs a final version before it asks. This prevents deciding on an old version but limits recovery.
- **Language:** [Nine forms](by_form.csv) of seven languages: Vietnamese (Latin and Chữ Nôm), Uyghur, Mongolian (Cyrillic and traditional), Manchu, Mandarin, Japanese and Korean. The [text fixtures](replies.csv) are constructed, not native-speaker evaluations. The question is one abstract restatement request shown in English; replies are full written instructions. No live dialogue, ASR, translation, new LLM inference or human response data. The same small grammar covers all these templates. Agreement across forms is a consistency check, not nine independent replications.
- **Trust:** The register can compare a candidate against a trustworthy copy of the intended text. It is not an actuation channel. If that trusted copy is itself wrong, the [previous counterexample](../semantic_queue/README.md) still applies. The source cannot change intent after closure. The reply process is synthetic and independent between attempts; systematic misunderstanding, fatigue or shared bottlenecks could reduce the gain. Questions count interruptions; they do not measure the cost to a person.

## Implementation and audit

[clarify.py](clarify.py) reuses the [delay tape](../script_queue/experiment.py) and [semantic verifier](../semantic_queue/verify.py). Register confirmation and service opening at tick 8 are both required. A fresh original that passes can still win a race, including a tie. At most one question is outstanding. Retry after an unusable answer or seven ticks of silence if time remains. A response at tick 20 counts. No new question is sent at tick 20.

Round trip delay is uniform on 1–7 ticks. For each order and attempt, sample a reply type independently: faithful 68%, silence 10%, old version 6%, another order 4%, changed meaning 8%, unreadable 4%. These are illustrative inputs, not estimates. Old replies use the first request with a preceding version tag; cross-talk uses the next order cyclically. The retransmission control substitutes the originally transmitted wording for the fresh wording under the same fault schedule. The controls relax **reply** checks, not the initial order check.

The ledger uses zero-based order IDs. Codes 0/1 request water/tea, 2/3 forbid water/tea, 4/5 switch away from water/tea. Actions: -1 unresolved, 0 cancel, 1 water, 2 tea. Time 99 means absent. Reply kinds 0–5 follow the probability list above; -1 means not asked. Winner 1/2 = first/second reply, 0 = original or unresolved. Wait is capped at the decision deadline and measured from opening in simulation ticks.

Python parses the text on CPU. CUDA tensors compare parsed meanings, simulate event races and enforce reply identity, deadline and retry logic. No ground-truth action or scene label enters the decision rule. The customer generator uses the source instruction to generate a reply, not the simulator's action label. We compare all per-order traces across writing forms before storing one common ledger and require CPU/GPU agreement using the same algorithm. The no-question baseline matches the prior run's per-order simulation and saved aggregate tables. This is a simulation test, not a proof or a guarantee for arbitrary inputs.

From this directory, use Python 3.12 with NumPy and CUDA PyTorch as in [run.json](run.json):

```sh
python clarify.py
python -m unittest -v
```

The [tests](test_clarify.py) can also run on CPU alone against the retained outputs. The film uses the [same fonts, Edge, Playwright, Pillow, FFmpeg and local Kokoro assets](../script_queue/METHODS.md) as prior episodes. Its checks bind narration to measured counts and order 466.

```sh
node ../script_queue/typeset.cjs playwright --semantic
python movie.py --voice PATH_TO_KOKORO_ASSETS
python movie.py --preview
python movie.py --render
ffmpeg -v error -xerror -i ask-before-pouring.mp4 -f null -
```

[Release](https://github.com/rbajaj5/neural-hanzi/releases/tag/clarify-queue-v1) · 4,945 frames, H.264 1920 × 1080 at 24 fps, AAC 48 kHz, English synthetic narration (af_heart), 24 caption cues. CPU render and mux 51.71 s excluding synthesis, simulation and typesetting. MP4 SHA-256: `22ee96d9e9163f504fceea8c6eea8e84eac4ba4f148f25d7942cfe6c9e4515df`.
