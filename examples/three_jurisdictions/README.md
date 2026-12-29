# Three replies, one mistake?

[![Three replies, one mistake?](cover.png)](https://github.com/rbajaj5/neural-hanzi/releases/download/jurisdiction-triples-v1/three-jurisdictions.mp4)

**[Watch the narrated film (3:38)](https://github.com/rbajaj5/neural-hanzi/releases/download/jurisdiction-triples-v1/three-jurisdictions.mp4)** · [Captions](three-jurisdictions.srt) · [Cube moves and proof](CUBE.md) · [Full metrics](results.json)

Which country should a retrieval agent search? Unlike the [Swiss-only study](../swiss_clarification),
the answer changes the available documents here. The articles are real.
The prompts, chosen references and two reply models are experimental.
There were no clients or live legal decisions. This is not legal advice.

**Finding.** When replies were independent, voting reduced wrong-country
routes from 7.67% to 0.89% compared with checking one reply. Retrying
once instead returned more exact targets, but made more routing mistakes.
When the replies copied one source, voting changed no decisions and
still required three requests. This is a controlled comparison of
assumptions, not evidence that three real agents are independent.

## Country selection and article selection

We asked each of [30 English questions](tasks.csv) with each of three
intended jurisdictions: 15 topics, two phrasings per topic, 90 cases.
Within each triple the query text is identical and has no country cue.
Each case has one project-selected target, including its country. A different
article may still be relevant. There has been no independent legal review.

| Search | Target first | Interpretation |
|---|---:|---|
| Search all 81 articles | 21/90 | One result per wording can match at most one of three targets: ceiling 30/90 by design. |
| Supply the correct country | 54/90 | 22/30 Swiss, 13/30 German, 19/30 Dutch. The target was in the first three for 72/90. |

The second row assumes a perfect country signal. It is not a measurement
of human clarification. Neither score is directly comparable to the Swiss
competition task or its citation F1.

**Two test cases.** The equal-treatment question (`q=2`) ranks NL:1 first
when pooled. Country filtering retrieves CH:8, DE:3 and NL:1, respectively.
In the judicial-review-of-detention scenario (`q=1`), CH:31, DE:104
and NL:15 each rank **second** inside their own country. Another country
question cannot fix that ordering. A second-candidate review is a possible
next step, not an evaluated intervention. [Every rank and winner](rankings.csv).

## The matched replay

Every rate below uses **all** 23,040 cases per row (90 cases × 256 schedules).
Top 1, wrong country, another article in the intended country, and unresolved
partition the cases. Asks and wait are per-case means. Ticks are simulated,
not GPU seconds. [Results by country, conditional accuracy and seed ranges](results.json).

| Contents | Policy | Top 1 | Wrong country | Other article | Unresolved | Asks | Wait |
|---|---|---:|---:|---:|---:|---:|---:|
| Independent | Trust one readable reply | 42.99% | 14.38% | 28.49% | 14.14% | 1.00 | 4.30 |
| Independent | Check one | 41.05% | 7.67% | 27.17% | 24.11% | 1.00 | 4.30 |
| Independent | Check + retry | 49.50% | 9.11% | 32.73% | 8.67% | 1.24 | 5.25 |
| Independent | Vote on three | 45.74% | 0.89% | 30.39% | 22.99% | 3.00 | 6.05 |
| Copied | Check one | 41.05% | 7.67% | 27.17% | 24.11% | 1.00 | 4.30 |
| Copied | Check + retry | 41.05% | 7.67% | 27.17% | 24.11% | 1.24 | 5.35 |
| Copied | Vote on three | 41.05% | 7.67% | 27.17% | 24.11% | 3.00 | 5.83 |

[Simulation](triples.py) uses seeds 8125 through 8380. Each simulated
reply is faithful 68%, silent 10%, stale version 6%, other request 4%,
current but wrong country 8%, or unclear 4%. Stale and other-request
labels are uniform over the three countries. Wrong current labels are
uniform over the two alternatives. Reply delays are uniform from 1 to 7
ticks; silence waits 7. These are assumed rates, not empirical estimates.

All arms see the same first reply. Checking requires the current request ID,
version and a usable country. It cannot detect a validly bound lie or error.
A retry is sequential, only for unusable replies, and due by tick 12 inclusive.
The triple asks simultaneously, waits for all three slots including timeouts,
and requires two matching checked labels. There is no tie-break or default
country. The copied arm shares content and error type, not delivery lags.
No routing policy reads the intended label. More seeds do not create more
independent questions. Next: vary partial dependence and ask native reviewers
to adjudicate alternative references on held-out dialogues.

## Two tensors

- [Retrieval](tensor.csv): `hit[question, intended, searched]`, shape 30 × 3 × 3.
  A match requires country and article. Off-diagonal zeros are structural,
  not evidence of a model learning national boundaries.
- [Reply counts](reply_tensor.csv): for each source model and intended
  country, a 4 × 4 × 4 block indexes the three checked replies, including
  `none`. Counts are aggregated over questions and seeds. The simulation
  joins each decision to its own retrieval row **before** aggregation.
  [Block checks](blocks.json) show what changes under reordering.

In the film: 00:43 detention, 01:35 reply cube, 02:03 mathematical
interlude, 02:24 independent results, 02:54 copied-source stress test.

## Data and reproduction

Use Python 3.12, NumPy, PyTorch. The published tables support offline CPU
tests without any downloads. Run from this directory:

```sh
python -m unittest -v
python blocks.py
python triples.py  # CUDA replay and CPU comparison
```

To rebuild the article rankings install CUDA PyTorch, Transformers,
safetensors and requests. Supply the source material under its own terms.
No government text, Kaggle rows, weights or private correspondence are
bundled. The two government sources were read as visible webpage text;
manual export is required for a fresh retrieval run.

1. [Swiss Kaggle archive](https://www.kaggle.com/competitions/llm-agentic-legal-information-retrieval/data): `laws_de.csv`, BV articles 7–36 including 10a and 29a (32). We use the law texts, not Kaggle questions.
2. [German Basic Law](https://www.gesetze-im-internet.de/gg/BJNR000010949.html): articles 1–19 including 12a, 16a and 17a, plus 101–104 (26), snapshot with March 2025 amendment. Export to `build/DE.txt`.
3. [Dutch Constitution](https://puc.overheid.nl/mp-bundels/doc/PUC_33051_10/20230222/): 22 February 2023 snapshot, articles 1–23. Export to `build/NL.txt`.

For each UTF-8 text export, put each heading (`Art 1` or `Artikel 1`)
alone on a line, followed by the body with one paragraph per line. Keep
inline link text, omit navigation, page labels and footnotes. The importer
removes paragraph numbers like `(1)` and `1.`, normalizes whitespace and
checks [all article fingerprints](documents.csv). A different edition or
format can fail these checks; do not present a changed corpus as this run.

```sh
python sources.py
python model_files.py
python index_study.py PATH_TO_COMPETITION_ZIP
python triples.py
python blocks.py
python -m unittest -v
```

[Retrieval](index_study.py) uses pinned [multilingual E5 small](https://huggingface.co/intfloat/multilingual-e5-small)
with query and passage prefixes, masked mean pooling, unit normalization,
512-token cap, 144-word chunks, stride 110, and maximum cosine per
article. The CUDA run used an RTX 5070 Ti Laptop GPU. [Run metadata](retrieval.json)
records the model revision, peak allocation and versions. CPU ranking
was checked from the same embeddings, not an independent CPU model run.
A second CUDA run reproduced [rankings](rankings.csv) and [hit tensor](tensor.csv)
byte for byte. Queue metrics and histograms were also recomputed on CPU.

## Film

[Shared renderer setup](../script_queue/METHODS.md) uses Pillow, Windows
fonts, FFmpeg and a local Kokoro synthetic English voice. The real timing
of the CPU render and mux was **44.87 s**, excluding retrieval, simulation
and voice synthesis. 1920 × 1080 H.264, 24 fps, 5,221 frames, AAC 48 kHz.
[Release](https://github.com/rbajaj5/neural-hanzi/releases/tag/jurisdiction-triples-v1).
SHA-256: `8350974aaf9b156f6086bf0996c3584ff45540dc932f0db1e2fedff5d5cd2de5`.

```sh
python movie.py --voice PATH_TO_KOKORO_ASSETS
python movie.py --preview
python movie.py --render
ffmpeg -v error -xerror -i three-jurisdictions.mp4 -f null -
```
