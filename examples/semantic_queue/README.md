# Same order? Checking meaning before a robot pours

[![Watch the narrated comparison](cover.png)](https://github.com/rbajaj5/neural-hanzi/releases/download/semantic-queue-v1/same-order.mp4)

**[Watch the film (3:47)](https://github.com/rbajaj5/neural-hanzi/releases/download/semantic-queue-v1/same-order.mp4)** · [Captions](same-order.srt) · [Release](https://github.com/rbajaj5/neural-hanzi/releases/tag/semantic-queue-v1) · [Original timing study](../script_queue/README.md)

The dispenser has a reliable final version number. But **请不要给我水。** (please do not give me water) reaches it as **请给我水。** (please give me water). Both are well-formed. The version is right. The action is wrong.

This follow-up tests a stronger assumption than the [first replay](../script_queue/METHODS.md): at decision time, the dispenser can also consult an independent, trusted copy of the intended order **for that version**. It compares requests and prohibitions before it acts. If the source knows the exact command, transmitting structured fields directly would be simpler. This experiment models checking a rewritten message, not recovering lost information from nothing.

## Which changes passed?

The [306 constructed pairs](decisions.csv) cover Vietnamese (Latin and Chữ Nôm), Uyghur, Mongolian (Cyrillic and traditional), Manchu, Mandarin, Japanese and Korean. Each form contributes 34 cases. A count is a fixture, not a speaker or an independent sample of language use.

| Check | Identical accepted / 54 | Valid variants accepted / 108 | Missing negations caught / 36 | All meaning changes wrongly accepted / 144 |
|---|---:|---:|---:|---:|
| Exact NFC text | 54 | 0 | 36 | 0 |
| Qwen3-4B, both orders | 54 | 72 | 28 | 35 |
| Drink and polarity, explicit recipient | 54 | 72 | 36 | 0 |
| Same rules + known sole recipient (post hoc) | 54 | 108 | 36 | 0 |

The first rule-based version **deferred**, rather than contradicted, all 36 omitted-recipient variants. The single-customer extension was added after inspecting these misses. Its result measures coverage of these templates, not generalization. The other valid variations are 54 wording changes and 18 reversed clause orders. Labels ignore politeness, treat the two clauses as one atomic instruction, and assume a single recipient. They do not cover discourse where the last clause supersedes the first.

Of the 36 direct negation losses, 18 turn a prohibition into a request; 18 turn a switch into two positive requests. A separate 18 use new wording as well as inverted polarity. The other changes swap drinks, add prohibitions or drop a clause. [Scores by change and writing form](scores.csv) separate errors from referrals. In this one prompt configuration Qwen missed four of four direct deletions in traditional Mongolian and four of four in Manchu. Those are small sets with shared templates, not evidence of a cause or a language ranking.

## What happened at the counter?

[Full queue replay](replay.csv) · mixed stress, jitter, seed 87729. Each row below applies separately to **each** of nine writing forms. The 4,096 schedules per form are matched, not nine independent trials. There are 3,072 live orders and 1,024 cancellations. **Every** cancellation is rewritten as a positive request; other messages are paraphrased. This is fault injection, not an estimated incidence rate.

| Policy | Correct live | Wrong drink | Poured after cancellation | Unresolved at deadline |
|---|---:|---:|---:|---:|
| Final version only | 2,895 | 0 | 956 | 245 |
| Final version + exact text | 0 | 0 | 0 | 4,096 |
| Last arrival + session meaning | 2,478 | 594 | 855 | 169 |
| Highest version seen + session meaning | 2,509 | 563 | 577 | 447 |
| Deadline + session meaning | 2,972 | 100 | 68 | 956 |
| Final version + session meaning | 2,895 | 0 | 0 | 1,201 |

The 1,201 are **177 unserved live requests and all 1,024 cancellations**. Blocking a corrupted request is not the same as confirming a cancellation. No automatic repair or human reply was simulated. A trusted copy can also be wrong: in the common-fault control both copies lost the prohibition, and final version plus meaning again poured after 956 cancellations.

The learned check varies by writing form. For instance, in the same mixed jitter condition, confirmation plus Qwen served 2,895 correct live orders in Mandarin, none in Cyrillic Mongolian and 2,895 in Manchu. It poured after 0, 0 and 956 cancellations respectively. The first two zeros therefore mean very different things. See the CSV rather than pooling scripts.

## What grammar can tell us

[Gabriel Carroll](https://www.math.harvard.edu/media/gabriel_carroll.pdf) distinguishes the expressive capacity of a grammar from identification in Gold's learning model. [Vishnikin and Okhotin, §2–3](https://arxiv.org/abs/2505.14559) show how a single lexical category per symbol still permits different reductions. Their encoding result is not a semantic correctness theorem.

[syntax.py](syntax.py) independently enumerates binary reductions, reproduces Example 3 (two outcomes, `p/p` and `p\p`), and checks a tiny *phrase* lexicon built from the example families. Each segment has one category. Both “give me” and “do not give me” can be assigned S/N, followed by water:N, giving S. In suffix forms N precedes N\S. We check each clause separately. [All 36 lost-negation variants parse](syntax.json), including both clauses of a double request. This CPU diagnostic uses known phrase boundaries inferred from water/tea alternatives, not a learned grammar or an unrestricted parser. Unique categories, a successful parse, the intended action, and the current order are different questions.

## How it works

1. [cases.py](cases.py) combines the [original words](../script_queue/sentences.json) and [variants](variants.json). These are synthetic engineering examples, not native-speaker-reviewed translations, recordings, or a claim of historical authenticity. See [language references](../script_queue/METHODS.md), including alternative Nôm spellings for [xin](https://hvdic.thivien.net/nom/xin) and [chớ](https://hvdic.thivien.net/nom/ch%E1%BB%9B). Native review and a frozen, unseen set with distractors and multiple speakers are next steps.
2. [score_qwen.py](score_qwen.py) scores 468 unique directed prompts for 306 pairs using local [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554). The prompt receives the language, tag and texts, not gold flags or case type. Accept if A (same) gets at least 0.5 of the A/B probability mass in each order. Forced-choice ratios are not calibrated confidence. [Raw votes and A+B mass](qwen.csv) · [prompt and GPU details](inference.json). No training.
3. [verify.py](verify.py) normalizes NFC, matches whole clauses on CPU and encodes four bits: request water/tea and prohibit water/tea. CUDA compares source and candidate slots and combines model votes. The session condition permits an unstated recipient in the candidate only. Unknown text goes to review. The dispenser separately declines contradictory or multiple positive orders. It acts on the **received** text, never on the scoring label. In the tables 1 = pass, 0 = block, -1 = review for gates; for actions 0 = acknowledge cancellation, 1/2 = water/tea, -1 = no action.
4. [experiment_v2.py](experiment_v2.py) applies these decisions to the [original simulator](../script_queue/experiment.py) on CUDA. A message cannot actuate if its gate blocks or defers it. For the confirmed policy, the separate register must also have arrived and match the highest seen version. The trusted comparison copy is available without extra latency at message processing, not a signal that a final update exists. Inference time is not modeled as transport delay. All arms share the same received-text decoder.
5. Six conditions: unchanged text, rephrasing, implicit recipient on simple messages, lost prohibition on cancellations, mixed, and both copies corrupted on cancellations. Cross with 5 gates, 4 timing policies, 9 forms and 3 channels (ordered, jitter, confirmation outage) = **3,240 rows**. In the mixed condition, cancellation refers specifically to a stand-alone stop, not the negative clause in a switch. CPU checks all GPU actions, ticks and versions using the same code; this is a consistency check, not independent formal verification.
6. [Cache test](run.json): preapprove an intact message, then deliver the changed wording with the same order and version. A version-only cache reused 36/36 approvals. Keying on order, version, language/script, both texts and rule revision reused 0/36. The film uses an illustrative order number. This separate CPU test is analogous to [analysis invalidation](https://llvm.org/docs/NewPassManager.html), not a finding about a compiler. In a live system also bind recipient/session identity and invalidate on context changes.

## Reproduce

From this folder, Python 3.12 with the versions in [run.json](run.json) and [inference.json](inference.json):

```sh
python -m unittest -v
# Optional: re-score with local snapshot at the exact revision above; otherwise use qwen.csv.
python score_qwen.py PATH_TO_LOCAL_QWEN_SNAPSHOT
python experiment_v2.py
python syntax.py
python -m unittest -v
```

The tests work on CPU with PyTorch and NumPy, no checkpoint. The CUDA replay consumes the saved scores and checks that pair order and texts match. Model inference requires Transformers, safetensors and an idle CUDA GPU with at least 9.5 GiB free. On the RTX 5070 Ti Laptop GPU the BF16 inference loop took 20.35 s, peak PyTorch allocation 7.77 GiB. Floating point results may vary. The revision is a provenance label; supply the corresponding snapshot.

For the film use the [first film's dependencies and fonts](../script_queue/METHODS.md). Put Playwright on the Node module path or replace `playwright` with its package directory. The movie checks the reported counts before encoding.

```sh
node ../script_queue/typeset.cjs playwright --semantic
python movie.py --voice PATH_TO_KOKORO_ASSETS
python movie.py --preview
python movie.py --render
ffmpeg -v error -xerror -i same-order.mp4 -f null -
```

H.264, 1920 × 1080, 24 fps, 5,437 frames; English synthetic narration (Kokoro af_heart), AAC 48 kHz and 27 caption cues. CPU render and mux 54.89 s excluding speech generation, typesetting and experiments. MP4 SHA-256: `8d1e3d8d968408f77583e235281700897146a64e3b7c30de1d1de8fbc409efd8`.
