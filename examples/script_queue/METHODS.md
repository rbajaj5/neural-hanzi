# How the order replay works

This is a finite-language simulation, not learned translation or a device test. The question is whether the order in which messages arrive is good evidence of the customer's final instruction. We hold text interpretation fixed to isolate scheduling.

## Text

[Sentences](sentences.json) contains two requests and two prohibitions in seven languages with nine orthographic variants. Two more messages per row concatenate a prohibition and a request for the other drink. We assume these intended meanings. Entries are authored for this demonstration, not quotations or a gold corpus. Native readers, especially of chữ Nôm, traditional Mongolian and Manchu, should verify orthography, register and interpretation before any linguistic study. This test makes no claim about language families.

Reference points for constructing the examples, not validation of the full sentences:

- Vietnamese [cho](https://hvdic.thivien.net/nom/cho), [tôi](https://hvdic.thivien.net/nom/tôi), [đừng](https://hvdic.thivien.net/nom/đừng), [nước](https://hvdic.thivien.net/nom/nước), [trà](https://hvdic.thivien.net/nom/trà) in the Hán Nôm dictionary. We use one of multiple character choices.
- [Uyghur phrasebook](https://www.kenjisoft.com/en/phrasebook) and [Uyghur grammar](https://www.uyghurche.net/wp-content/uploads/2022/06/Engesaeth_A-Textbook-of-Uyghur-Grammar-Vol-2.pdf).
- Mongolian [personal pronoun](https://mongoltoli.mn/dictionary/detail/60785), [give](https://en.wiktionary.org/wiki/өгөх), [historical corpus](https://www.mongoliancorpus.org/text/XBM165/script) and [classical script sample](https://www.columbia.edu/kermit/new/utf8.html). The two rows are parallel requests, not font substitutions.
- Manchu Studies Group [verbs](https://www.manchustudiesgroup.org/wp-content/uploads/2020/07/Handout-3-Verbs.pdf) and [negation](https://www.manchustudiesgroup.org/wp-content/uploads/2020/08/Lesson-11-Negation.pdf), [water](https://en.wiktionary.org/wiki/ᠮᡠᡴᡝ) and [tea](https://en.wiktionary.org/wiki/ᠴᠠᡳ). The opening noun study is [here](README.md#earlier-word-test-one-resource-eight-written-forms).

CPU code normalizes Unicode to NFC and pads UTF-8 data to 128 bytes. GPU tensors compare whole strings exactly against a six-message list per form. This tests byte preservation and protocol decisions, **not** generalization: the queries are the same strings, converted through NFD, plus malformed controls. No word segmentation, ASR, LLM, translation model, phonetic evaluation or natural-language inference. The decision code is 1 water, 2 tea, 0 cancel, -1 no decision. A missing punctuation mark, an unknown string and a contradictory two-sentence input are outside the list. Unknown text does not authorize an action.

## Timing and matching

Each of 4,096 orders is a separate one-customer replay, not a single long queue. The first request is sent at tick 0; edits close at 4. There are 1,024 cases each of unchanged, switched drink, cancellation, and renewed same request. The two initial drinks are balanced within each subgroup. A source register issues a trustworthy final version number at tick 4, not the drink choice. It travels separately. One irreversible decision is possible from tick 8 through tick 20 inclusive. Process arrivals before deciding, breaking simultaneous deliveries in favor of version 2. Time is synthetic, not measured wall time.

| Channel | V1 arrival | V2 if issued | Final version notice |
|---|---|---|---|
| Ordered | 1 | 5 | 6 |
| Jitter | uniform integer 1–15 | uniform integer 5–16, 8% loss chance | uniform integer 5–12 |
| Outage | same as jitter | same as jitter | same as jitter, independently suppressed with probability 0.25 |

The four arms use the same schedules. Arrival uses the last received payload. Version uses the greatest observed version. Confirmed requires the final notice plus that version's payload; otherwise it abstains at the deadline. Deadline waits until tick 20 and uses the greatest version seen, with no notice requirement. Waiting alone is not confirmation. The register is additional information, not a better classifier. We do not model implementation cost, malicious notices, simultaneous operators or extra updates after closure.

Replay uses [seed and settings](run.json) and NumPy's default generator. CUDA applies exact matching, version updates, confirmation gating, timeouts and actions. Summaries and a separate scalar event-list reference run on the host. All 442,368 policy executions (3 channels × 4,096 orders × 9 forms × 4 policies) are checked for equality across writing variants and against the independent reference. **They are not 442,368 independent samples.** No per-language accuracy differences can be inferred. Every form shares the same labels and timing, so the [ledger](ledger.csv) stores one row per channel and order. No rate estimates for real traffic.

Ledger payload codes: 0/1 request water/tea, 2/3 cancel water/tea, 4/5 switch away from water/tea. An empty v2 means none issued. Tick 99 means unavailable, version 0 means no commit. The expected and policy columns use the action codes above. Stale counts even a renewed request whose older version happens to give the right drink. Wait is ticks to decision from opening, capped at 12 across all orders, including cancellations and abstentions. Mean wait is not GPU processing time. The [summary](summary.csv) reports live and cancelled errors separately. The film's example is the first jitter order where water changes to tea, both messages arrive reversed before tick 8 and confirmation comes later.

Two out-of-grid checks: an unrecognized message remains unresolved unless a supported update replaces it; an edited cancellation replaced by a valid water request under the correct version fools every policy. The latter is an input substitution, not a model-generated translation error. The displayed Vietnamese example loses its prohibition. Use of other variants does not imply a one-word edit in every language.

## Reproduction

Python 3.12, NumPy and CUDA PyTorch as listed in [run.json](run.json). From this directory:

```sh
python experiment.py --device cuda --check
python experiment.py --device cpu --check
```

Omit --check to regenerate the CSVs and metadata. The small [earlier test](probe.py) is separate. The film uses Pillow, Node with Playwright and Edge, Segoe UI, Georgia, Consolas, Arial, Microsoft YaHei, Yu Gothic, Malgun Gothic and Mongolian Baiti, FFmpeg with libx264/AAC, kokoro-onnx with local kokoro-v1.0.onnx and voices-v1.0.bin (af_heart). No remote speech service. The timeline slows and holds decision ticks for explanation.

```sh
node typeset.cjs
python movie.py --voice PATH_TO_KOKORO_ASSETS
python movie.py --preview
python movie.py --render
ffmpeg -v error -xerror -i tea-or-water.mp4 -f null -
```

[Release](https://github.com/rbajaj5/neural-hanzi/releases/tag/tea-or-water-v1) · H.264 1920 × 1080, 24 fps, 4,405 frames, English synthetic voice and [22 captions](tea-or-water.srt). CPU render and mux 39.77 s excluding synthesis, simulation and typesetting. SHA-256: `2f8ad959beff2a5c212199287df27efaeec5f2415f69321f3a85113e1c5760fb`.
