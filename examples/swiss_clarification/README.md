# Which jurisdiction? A queue-aware Swiss citation experiment

[![Watch the narrated experiment](cover.png)](https://github.com/rbajaj5/neural-hanzi/releases/download/swiss-clarification-v1/which-jurisdiction.mp4)

**[Watch the film (3:09)](https://github.com/rbajaj5/neural-hanzi/releases/download/swiss-clarification-v1/which-jurisdiction.mp4)** · [Captions](which-jurisdiction.srt) · [Results](results.json) · [Per-question counts](counts.csv) · [Data audit](data_audit.json)

**Asking did not beat using the Swiss scope already supplied by the task.** Retrying a lost or invalid reply recovered coverage, but added no jurisdiction information. This is a single-collection control, not a test of whether clarification works across legal systems.

## Real retrieval

We used the [Kaggle LLM Agentic Legal Information Retrieval archive](https://www.kaggle.com/competitions/llm-agentic-legal-information-retrieval/data). The labels below are exact citation strings scored using per-question F1 and then averaged, following the [competition metric](https://www.kaggle.com/competitions/llm-agentic-legal-information-retrieval/overview/faq). F1 = twice the number of matching citations divided by the combined predicted and reference set sizes. It is **not** the percentage of questions answered correctly. No hidden test labels, competition submission, generated legal advice, or real user replies.

| Evaluation | Retriever | Original input | Add Switzerland | Add Germany | Add Netherlands |
|---|---|---:|---:|---:|---:|
| Validation, 10 | Hybrid | 0.01038 | 0.01454 | 0.01454 | 0.01454 |
| Validation, 10 | TF-IDF | 0.01056 | 0.01056 | 0.01056 | 0.01056 |
| Five-fold held-out, 1,139 | Hybrid | 0.04085 | 0.03987 | 0.04040 | 0.04026 |
| Five-fold held-out, 1,139 | TF-IDF | 0.04440 | 0.04453 | 0.04440 | 0.04440 |

The apparent validation gain was **one extra exact hit** on question 6, from three matches to four overall. The two wrong-country labels achieved the same aggregate score. These are wording controls, not foreign judgments. The index never switches jurisdictions. Even the original-input arm uses Swiss-specific agents. A German-language document is not evidence that German law applies.

Over the larger split the Swiss prefix improved 27 hybrid scores, reduced 47 and tied 1,065. Mean change −0.000975, descriptive paired bootstrap percentiles [−0.001886, −0.000060]. For TF-IDF, 7 improved, 4 declined and 1,128 tied; change +0.000133 [−0.000325, +0.000558]. These are 2.5th and 97.5th percentiles over 5,000 resamples of paired out-of-fold differences (seed 211), not formal confidence bounds: training folds overlap, cases may be related, and there was no refitting in the bootstrap. The training and validation sets are not interchangeable.

### Why the scores are low

This is a bounded **similar-question citation voter**, not a full-text search over the entire corpus. It can only propose a citation that appeared in a training answer and is present verbatim in the corpus. On validation, just **51 of 251** reference entries were reachable. An entry counts once per question, not once across the whole collection. The oracle ceiling is limited even before ranking. Improving candidate recall should precede claims about a production RAG.

- The local ZIP contained 1,139 labeled training questions, 10 validation questions, 40 unscored test questions, 175,933 statute rows and 2,476,315 court rows. No missing labeled fields or normalized exact train/validation duplicates. We did not test for near-duplicates.
- [data_check.py](data_check.py) scans both document files for exact ID membership. All 251 validation entries matched. Of 4,659 training entries, 1,340 were not exact corpus matches. We retain these in the evaluation denominator. This does not establish that the references are legally wrong. The cache is a corpus intersection, not a prediction list. Labels in held-out rows never enter the voting matrix.
- [retrieve.py](retrieve.py) imports the [Swiss Legal RAG](https://github.com/samiulabir201/swiss-legal-rag) Omnilex heuristic planner, decomposition, supplementary rewrite, supportive and repair agents, orchestrator, candidate type and F1 functions. These are deterministic query agents, not generative LLM calls. We did **not** run the separate full Omnilex beta pipeline. The custom retriever adapts the TF-IDF transfer experiment in Ravi's Swiss Legal QuadriFy validation notebook.
- Fit word unigrams/bigrams (20,000 features, sublinear TF, Unicode accent stripping) on the outer training fold only. Hybrid is 50% lexical cosine plus 50% frozen [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) cosine, mean pooling, 256-token truncation. The encoder is not a specialized multilingual legal model. No fine-tuning or translation. We precompute all possible variant branches for batching; the planner selects the branches used.
- Each variant votes using its top 20 neighboring training questions with similarity at least 0.01. Each eligible citation receives that neighbor's similarity. Retain up to 30 positive citations per variant. The orchestrator merges by maximum score and keeps up to 30. The jurisdiction prefix is applied **before** decomposition. Token budgets, decomposition and term weights can change, not just meaning.
- Separate validation uses all training rows. Cross-validation shuffles the training set into five folds with seed 87729. Every training question is evaluated once outside its index. The [counts](counts.csv) use zero-based local row numbers within each fold, not dataset IDs. [Run details](run.json) include source and checkpoint hashes.

## Simulated clarification

The real retrieval runs were cached by input condition. We then asked **“Which jurisdiction should I search?”** with the [preceding clarification experiment's](../clarify_queue/README.md) fault probabilities. It is a closed-world stress test: Switzerland is known and enforced, so even an ideal reply produces exactly the same query as adding the country directly. The interesting quantities are lost coverage, interruption cost and the effect of stale replies. These are not sampled human behaviors.

Hybrid, 1,139 out-of-fold questions, averaged over **256 matched schedules**. An abstention scores zero in the all-query column. Coverage is the fraction returning an answer, not correctness.

| Policy | All-query F1 | Answered-only F1 | Coverage | Questions per request | Wait (ticks) |
|---|---:|---:|---:|---:|---:|
| Original input | 0.04085 | 0.04085 | 100% | 0 | 0 |
| Add known Swiss scope | 0.03987 | 0.03987 | 100% | 0 | 0 |
| Always receive correct reply | 0.03987 | 0.03987 | 100% | 1 | 4.00 |
| Trust any readable reply | 0.03426 | 0.03989 | 85.9% | 1 | 4.30 |
| Verify once | 0.02697 | 0.03973 | 67.9% | 1 | 4.30 |
| Verify, allow one retry | 0.03462 | 0.03985 | 86.9% | 1.32 | 5.60 |
| Retry, then use known scope | 0.03987 | 0.03987 | 100% | 1.32 | 5.60 |

[queue_study.py](queue_study.py) uses seeds 8125–8380. Each attempt independently has a 68% on-scope reply, 10% silence, 6% stale version, 4% other request, 8% conflicting country and 4% unclear answer. Stale and other-request replies draw uniformly from the three country names. A direct conflict chooses one of the two foreign labels. Round-trip delay is uniform from 1 to 7 ticks. Silence costs 7. One retry can be sent after failure, with a total deadline of 12 ticks inclusive. Ticks are not machine inference times. A trusted scope fallback is valid only because this benchmark stipulates the scope. It would not justify guessing in a real multi-country system.

CUDA handled neural embeddings, nearest-neighbor scoring, weighted voting and reply simulation. The CPU handled query planning, TF-IDF indexing, Unicode and exact citation evaluation. We checked queue metrics against a CPU rerun, not an independent full CPU encoding. The 256 schedules do not multiply the number of independent legal questions.

**Next experiment:** collect genuinely ambiguous questions with independently verified jurisdiction labels and separate country-specific indexes. Compare no question, trusted metadata, and selective questions only when the answer could change routing. Measure wrong-index selection, citation F1, abstention, waiting and user burden jointly.

## Reproduction

No competition texts, citation lists, model weights or private correspondence are distributed. Obtain the archive under its own terms and supply a local Swiss RAG checkout and MiniLM snapshot. Source fingerprints are recorded in [run.json](run.json). Python 3.12, CUDA PyTorch, Transformers, scikit-learn, NumPy, pandas, safetensors. From this directory:

```sh
python data_check.py PATH_TO_COMPETITION_ZIP
python retrieve.py PATH_TO_COMPETITION_ZIP PATH_TO_SWISS_LEGAL_RAG PATH_TO_MINILM_SNAPSHOT
python queue_study.py
python -m unittest -v
```

Only the first two commands require external data or weights. Tests can run on CPU using published counts. The film uses the [shared dependencies](../script_queue/METHODS.md), including Pillow, Windows fonts, local Kokoro and FFmpeg. The voice is synthetic English.

```sh
python movie.py --voice PATH_TO_KOKORO_ASSETS
python movie.py --preview
python movie.py --render
ffmpeg -v error -xerror -i which-jurisdiction.mp4 -f null -
```

[Release](https://github.com/rbajaj5/neural-hanzi/releases/tag/swiss-clarification-v1) · H.264 1920 × 1080, 24 fps, 4,544 frames, AAC 48 kHz. CPU render and mux 51.30 s excluding synthesis and research runs. SHA-256: `ebe585fb2a850db1e860ee71d4d48fb3bb3125cf817be67c2eaca62c342469a1`.
