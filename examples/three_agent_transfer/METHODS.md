# Replaying the three-agent pilot

## Audit the published evidence

Run in this directory with Python 3.11 or 3.12. The first four commands use the standard library. The fifth uses NumPy (tested with 2.4.6). For the optional final check, install the [ATIF 2.0.0 CLI](https://atif.harborframework.com/guides/sdks-and-tooling) under Python 3.12.

```sh
python -m unittest -v
python score.py
python aggregate.py
python dialogue.py
python dependence.py
atif validate --strict .
```

The public replay checks 676 original calls, 42 ranking calls and four speech calls. It verifies the prompt-sharing graph, sensitivity to a deliberately inserted leak, ballot aggregation, outcome tables, audio digest and boundaries. The DP test independently enumerates all 24 consensus orders for all 13,824 ordered triples of strict four-option ballots. The public replay trusts the per-choice match bits in [hits.csv](hits.csv). It cannot authenticate the underlying answer key without the data. [plot.py](plot.py) rebuilds the figure from [votes.csv](votes.csv).

To verify the match bits and all 722 exact prompt hashes, supply your own extracted competition directory. File hashes are in [manifest.json](manifest.json). Only `train.csv` and `laws_de.csv` are used.

```sh
python score.py --data DATA
python aggregate.py --data DATA
python dialogue.py --data DATA
```

All three [ATIF v2.0](https://atif.harborframework.com/spec/v2.0) documents passed strict validation with CLI 2.0.0. Each trajectory contains a redacted user input and an agent output. The extension `io.github.rbajaj5.transfer` records role, seed, case, prompt digest, stage and direct evidence parents. IDs are global across the three files. Parent links here mean supplied information. They are separate from ATIF subagent or fork relationships.

- In [agents.atif.jsonl](agents.atif.jsonl), look up `t031-independent-A`. Both copy calls on that case cite it. The two transfer calls instead cite `lesson`, whose parents are the three practice calls. Independent calls have no parents. Compare the same IDs for `t084`.
- In [rankings.atif.jsonl](rankings.atif.jsonl), append the three-letter output to its first parent's original vote. Reused A ballots count once per panel.
- In [speech.atif.jsonl](speech.atif.jsonl), each turn cites the speaker's initial choice and the prior peer turns it received as automatic transcripts. [dialogue.json](dialogue.json) holds the text sent, recognized text and audio offsets.

Raw legal text, key strings, server logs, paths and model internals are excluded. The traces are exported from actual model responses. They contain no simulated votes. Format validation checks structure. It does not prove model honesty or causal use of a message.

## Sampling and interpretation

[protocol.py](protocol.py) uses a seeded shuffle (712034) of the Kaggle training questions. Among 1,139 rows, 238 have a singleton gold string matching a law entry exactly. We restrict to questions up to 1,450 characters and provisions of 40–520 characters with simple article or paragraph citations. This left 145 rows and 124 distinct citation strings before further checks. Keep the first eligible question per distinct gold citation, requiring at least three distinct alternatives. The first three selected questions of at most 360 characters supply practice feedback. The other first 96 eligible cases are evaluated. No evaluation feedback enters inference. Different targets may still share topics, provisions or phrasing.

The evaluator inserts the target alongside the three highest scoring distinct alternatives in the same statute, then shuffles the four texts. Our BM25-style score uses terms of four or more letters, a single count per query term, k1 = 1.2 and b = 0.75. Citation identifiers are omitted. This deliberately selects hard lexical distractors and strongly disadvantages the lexical baseline (8/96). The reference always being present makes this easier than unrestricted search in another respect. No estimate of full search performance follows.

The primary outcome is the two-of-three first-choice vote, with a three-way split recorded as abstention. A singleton prediction against a singleton reference scores 1 for a match and 0 otherwise in [Kaggle's exact-set F1](https://www.kaggle.com/competitions/llm-agentic-legal-information-retrieval/overview/faq). There were no abstentions. A single seed per role and question is reused across arms and the six follower calls are shuffled per question. Those 96 panels per arm are paired, never 288 independent samples. [results.json](results.json) reports both directions of change, two-sided exact McNemar tests (all p = 1) and a 10,000-resample paired percentile bootstrap. These intervals resample questions only and are unstable with so few discordances. No repeated lessons, equal-length placebo or separate checkpoint comparison were run.

### Kemeny follow-up

The original choices were frozen before the ranking follow-up. [rank.py](rank.py) asks for the remaining three positions on all questions with any disagreement in any arm, plus the first three controls. B and C copied only A's first choice in the copy condition. They never saw A's lower positions. This yields 6 cases × 7 distinct ballots. The remaining 90 cases in each condition have unanimous first choices. Moving a strict first-place majority winner upward past any other option reduces total pair disagreements. Thus its first place is exact even when the suffix is unknown. Blank costs and order counts in [kemeny.csv](kemeny.csv) are deliberately unmeasured.

Following the [Kemeny DP project](https://github.com/rbajaj5/kemeny-dp-posets), let d(x,y) count ballots placing y above x. Set D(∅) = 0. To put x first in a nonempty set S, pay the sum of d(x,y) over other y in S, plus D(S without x). Minimize over x and add the counts of optimal suffixes for every minimizing x. Report all minimizing first choices. Ties never fall back to alphabetical order. The observed panels all had a strict first-place majority, so the winner comparison was determined before the extra calls. Lower rankings reveal disagreement costs.

### Shared errors and shared resources

[dependence.py](dependence.py) centers each column of the binary error matrix and divides the largest covariance eigenvalue by the trace. It also permutes B and C independently over questions, keeping A fixed. This destroys alignment by difficulty as well as by communication. It is a diagnostic control, not an estimate of copying. In the no-message condition all three failed together 20 times. Multiplying marginal error rates would predict about one such case under unconditional independence.

There is an exact limit to pair statistics. Take four ticks of demand with active sets {AB, AC, BC, empty} or {ABC, A, B, C}. In either history every client appears twice and every pair once. Both centered population covariance matrices equal 0.25 times the identity. Only the second history has a triple. The script checks both examples and recomputes policy means from [curbs.json](curbs.json), a two-metric extract of the earlier [CUDA replay](https://github.com/rbajaj5/delay-aware-runtime-assurance-lab/blob/ad3ee4196a00fda32c79b6903d9251a2aaf0e7b9/case_studies/fleet_interactions/batch.json). Each overlap tick counts one bay with two or more admitted vehicles for one tick. The externally imposed outage covers ticks 9–23. This is a reanalysis of the archived simulation, independent of the legal task.

## Fresh model run

Use an idle compatible GPU and a local [Qwen3-14B Q4_K_M checkpoint](https://huggingface.co/Qwen/Qwen3-14B-GGUF) matching the manifest in the ATIF header. We used the RTX 5070 Ti Laptop GPU and llama.cpp build 868803eb5, 41/41 layers on CUDA. Python 3.11 ran the text stages. Use new output directories outside the repository. Substitute local paths for uppercase arguments. The optional CUDA directory contains the matching backend DLL.

```sh
python run.py --data DATA --server SERVER --model GGUF --cuda-dir CUDA --out RUN
python rank.py --data DATA --server SERVER --model GGUF --cuda-dir CUDA --run RUN --out RANK
```

Review the new lesson for accidental quotations or identifiers before exporting. These commands create a fresh collection and check it against the local data.

```sh
python score.py --build RUN --root NEW --data DATA
python aggregate.py --build RANK --root NEW --data DATA
```

There are 3 practice calls, 1 lesson and 96 × 7 evaluation calls. Qwen used non-thinking chat framing, temperature 0.65 and constrained output for choices. All calls are stateless at the message level. The server reuses identical token prefixes. Input counts include cached tokens and generation counts can include a stop token. Per-call latency excludes tokenization and includes local request overhead. A always goes first, so prompt cache savings make raw latencies unsuitable for causal comparisons. Hardware and sampling variation may change a fresh run.

### Bengali round

Use the Python 3.12 CUDA environment and local models described in [Assured speech translation](https://github.com/rbajaj5/assured-speech-translation/blob/6cf5f4b04d248b61833b7444ef42becd319f44e5/PILOT.md). SPEECH is that project's root and MODELS contains `mms-tts-ben` and `whisper-small-bn-v2`. The imported modules are pinned by digest in [dialogue.json](dialogue.json). Run stages sequentially.

```sh
python voices.py --repo SPEECH --models MODELS --out BANK
python dialogue.py --data DATA --root NEW --bank BANK --model GGUF --server SERVER --cuda-dir CUDA --out TALK
```

[voices.py](voices.py) precomputes 16 possible clips and recognizes their quantized audio once. It imports the existing speech project's synthesis, WAV, specialized model and recognition functions. The four calls in [dialogue.py](dialogue.py) pick among those messages sequentially. Each receives the original task and its own initial vote. Only selected peer readbacks pass between agents. A closes the loop after B and C. The audio concatenates the four selected clips at their original rate with 350 ms gaps. Recognition ran before the conversation, with a fixed 84-token cap. Replacement characters in actual readbacks are retained. The spoken round is post hoc and excluded from the 96-case comparison.

The original run used [Meta MMS Bengali](https://huggingface.co/facebook/mms-tts-ben) (CC BY-NC 4.0 model) and [Whisper Small BN v2](https://huggingface.co/Noobbbbb/whisper-small-bn-v2). Synthetic speech is provided for research. No human speaker or commercial fleet is represented.

**Data credit.** Ari Jordan, [LLM Agentic Legal Information Retrieval](https://www.kaggle.com/competitions/llm-agentic-legal-information-retrieval), Kaggle, 2026. Training questions adapted by the host from Fan et al., [LEXam](https://arxiv.org/abs/2505.12864), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This pilot filters questions, constructs candidate sets and publishes derived results only.
