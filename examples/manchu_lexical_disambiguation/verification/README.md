# Can Qwen justify a reading before it plays?

[![Should we play this translation?](cover.png)](https://github.com/rbajaj5/neural-hanzi/releases/download/manchu-evidence-v3/manchu-evidence.mp4)

[Watch the 2:17 narrated comparison](https://github.com/rbajaj5/neural-hanzi/releases/download/manchu-evidence-v3/manchu-evidence.mp4) · [Captions](manchu-evidence.srt) · [Original comparison](../larger/README.md) · [Sources](../SOURCES.md)

**Qwen withheld all three confident mistakes. It also withheld all three
supported controls.** This experiment demonstrates the cost of blanket
abstention, not reliable recognition of the difference between Buddhist
expiation and commutation of a penalty.

### What the model saw

Each fresh request contained a passage and a proposed reading. No answer key,
source label or extra glossary was supplied. The candidate's own text may
repeat a dictionary hint. The verifier had to quote one to eight words from
the surrounding Manchu and explain the connection in English, or abstain.
The code checks for the exact quote outside the target family and a minimal
explanation, not the truth of an explanation. All 12 replies were explicit
abstentions, not parser failures or length limits.

| Claims shown to Qwen3-14B | Approved | Abstained |
|---|---:|---:|
| Saved blind answers | 0 | 3 |
| Saved assisted mistakes, all denying uncertainty | 0 | 3 |
| Authored readings matching the provisional rubric | 0 | 3 |
| Authored reversals of the relation | 0 | 3 |

For instance, the saved answer said “The ransom was paid with silver.”
The verifier noted that a possible dictionary meaning was insufficient.
But when given the intended reading about checking a payment in lieu of a
penalty, it still declined to endorse it. This is a second pass by the same
checkpoint, not an independent judge or a new score for the first study.
The controls need specialist review; the heading in particular is very short.
There is no estimate of accuracy among approved claims because none were approved.

### When the result arrives late

[Playback ledger](replay.json) · [Queue code](../evidence_queue.py) · [Plan](DESIGN.md)

Timing is synthetic, not measured inference latency. Each claim has four
schedules: a receipt at 120 ms, one at 480 ms, a missing receipt, or an
earlier revision's receipt at 30 ms followed by the current one at 120 ms.
The last uses the supported control's actual verdict (also abstention).
At the 300 ms deadline, the timer plays unless stopped; the queue defers
unless the current revision has an approval.

| Policy | Assisted mistakes played | Supported controls played | Mean decision time |
|---|---:|---:|---:|
| Immediate | 12/12 | 12/12 | 0 ms |
| Timer, release on expiry | 6/12 | 6/12 | 210 ms |
| Wait for any approval | 0/12 | 0/12 | 300 ms |
| Require matching approval | 0/12 | 0/12 | 210 ms |

The queue stops early on a matching refusal. The any-approval rule ignores
refusals. The timer's six mistakes are the late and missing cases across
three claims. **No stale approval was generated**, so there is no observed
advantage in playback quality from checking identity over simply requiring
approval. A [separate synthetic unit test](../test_evidence.py) exercises that
branch. The 192 decisions reuse three contexts across 12 claims, four
schedules and four policies, not 192 independent texts.

### Reproduce

[Verifier and exact prompt](../verify_context.py) · [First GPU pass](first-pass.json) ·
[Retained GPU pass](responses.json) · [Film renderer](../evidence_movie.py)

Both runs used the pinned Qwen3-14B Q4_K_M checkpoint on an RTX 5070 Ti Laptop
GPU, 41/41 layers on CUDA, four slots, greedy decoding, seed 714. Twelve
requests took 10.88 and 9.98 seconds respectively after loading. The second
run followed a source cleanup. All input hashes and all decisions matched;
7/12 explanations were byte-identical. The first file records the earlier
runner hash. The replay verifies the current runner hash against the retained run.

From `examples/manchu_lexical_disambiguation` with the [same inference setup](../larger/README.md#reproduce)
and [film dependencies](../README.md#rebuild-the-film):

```sh
python -m unittest -v test_evidence
python evidence_queue.py
python verify_context.py MODEL.gguf --server LLAMA_SERVER_EXE --cuda-dir CUDA_DIR --out replica.json
python -c "from evidence_queue import replay; print(replay('replica.json')['counts'])"
node typeset.cjs
python evidence_movie.py --voice KOKORO_DIRECTORY
python evidence_movie.py --preview
python evidence_movie.py --render
```

Movie: 3,295 frames at 24 fps, 1080p, H.264/AAC. Render and mux took
30.23 s excluding narration, typesetting and inference. MP4 SHA-256:
`250a81a9a3781f3847839b0e47cb2d8e5d88df98a2252cd6759f7f4be229a639`.
