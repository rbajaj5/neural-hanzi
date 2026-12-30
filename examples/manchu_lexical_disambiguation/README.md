# Can Qwen Recover Historical Lexical Distinctions in Manchu?

**Follow-up:** [Qwen3-4B versus Qwen3-14B: narrated film, paired results and reproduction](larger/README.md).
The original 4B study is preserved below.

[![What does redemption mean? Qwen reads historical Manchu](cover.png)](https://github.com/rbajaj5/neural-hanzi/releases/download/manchu-in-context-v1/manchu-in-context.mp4)

**[Narrated MP4 (2:28)](https://github.com/rbajaj5/neural-hanzi/releases/download/manchu-in-context-v1/manchu-in-context.mp4)**
· [Captions](manchu-in-context.srt) · [Film sources and build](#rebuild-the-film)

**Not in this pilot.** The blind model did not recover the target relation in
any of three selected historical contexts. A short dictionary note changed its
answers to the right broad word family in all three, but it still did not say
how expiating past wrongdoing differs from paying to commute a penalty.
No forced choice or fine-tuning.

[Findings and limitations](RESULTS.md) · [Witnesses and scans](SOURCES.md) ·
[Pre-run rubric](HYPOTHESES.md) · [Item ledger](results/items.csv) ·
[Counts, paired changes and matrices](results/summary.json) · [Short post](LINKEDIN.md)

![Blind and assisted comparison](results/scores.png)

## Why the same word matters

A repeated noun in the Manchu Diamond Sutra, a verbal modifier in a Qing Code
heading, and a noun in a historical dictionary's fiscal example pose different
translation problems. A good explanation must link the word to the local
relation. Even a correct dictionary gloss is not enough. The spelling contrast
*joligan* vs *jooligan* is tested **inside** each noun context.

[Vishnikin & Okhotin (2025)](https://arxiv.org/abs/2505.14559) study categorial
grammars that give each terminal a single category. Their result about a
homomorphic encoding of every context-free language concerns generative
capacity, not the uniqueness of meaning or the history of Manchu.
As a small illustration, [the category test](test_study.py) calls
[the existing reduction routine](../semantic_queue/syntax.py) on a noun and
a predicate seeking a noun on its left. Both proposed readings give the
same S reduction. The gloss is invisible to the rule. This is a toy type
check, not a parse of either witness or a replication of the theorem.

## Design

| Stage | Prompts | Scope |
|---|---:|---|
| E0 | 4 | Bare *joligan, jooligan, joolimbi, joolibure*; no gold contextual sense |
| E1 | 4 | Sutra phrase, Code heading, two dictionary phrases |
| E2 | 2 | Full sutra sentence and complete dictionary example (nominalized, not finite) |
| E3 | 1 | Sutra with surrounding explanation; no artificial legal paragraph |
| E4 | 4 | Manchu script vs matched Roman versions, including word alone |
| E5 | 5 | Alternative spellings; both repeated occurrences change together |
| E6 | 4 | All family occurrences masked, including the repeated word |
| E7 | 4 | Three order reversals and one name/diagnostic-clause deletion |
| E8 | 4 | Modern cue fragments × two spellings; not attestations |
| E9 | 3 | Dictionary-aided second run, same three anchors |

[Historical records](historical.json) and [constructed controls](constructed.json)
are distinct. The four constructed items are in the blind stream to avoid
metadata cues. The isolated and edited forms are probes, not new witnesses.
Pre-inference text freeze `da5d3aa6bac73c2116568e53d98d53d54974ba6f878d77f4e84e6147d34ef8b4`
is local, not an independent timestamp. The generator checks the checkpoint against
[the previous inference manifest](../semantic_queue/inference.json). This adapts
[its CUDA loading policy](../semantic_queue/score_qwen.py) but replaces the A/B
score with free generation. [Script replay](../script_queue/) and
[clarification](../clarify_queue/) motivate keeping representation and abstention
separate. Their authored examples and labels are not Manchu training or test data.

Only the [blind input](inputs/primary.jsonl) prompt string goes into each fresh
one-user chat; opaque IDs are for alignment. There is no system task description,
history, title, answer choice, Chinese gloss or retrieval call. [Assisted inputs](inputs/assisted.jsonl)
are used separately. The [key](scoring/key.json) never enters the inference
runner. [Freeze hashes](freeze.json), exact template reconstruction, character
and forbidden-term checks, and masking checks prevent accidental drift.
The raw files include generated IDs, standalone and in-passage target IDs, input
and response lengths and cap flags: [blind](runs/primary/answers.jsonl) ·
[assisted](runs/assisted/answers.jsonl). Only token spans overlapping the
marked word count; gaps count as punctuation, not measured lexical targets.

## Reproduce

From the repository root, with Python 3.12 (no model or GPU required to rescore):

```sh
cd examples/manchu_lexical_disambiguation
python freeze.py --check
python evaluate.py
python plots.py
python -m unittest -v test_study
```

The first two commands use only the standard library. Plots require Matplotlib
3.10.8. Tests also import the repository's earlier script-queue code (NumPy
and PyTorch; no CUDA calls for tests). Do not overwrite the original freeze.

For inference use a local copy of
[Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554)
at exactly that revision. All ten model, tokenizer and config files are
checked, including the three safetensors shards. No network access or
remote model code is needed by the runner. Replace MODEL_DIR with its path.
Use a new output root; existing runs are never silently replaced.

```sh
python verify_checkpoint.py MODEL_DIR
python infer.py MODEL_DIR primary replica
python review.py primary --root replica
# Rate only the shuffled answers in replica/primary/review.jsonl first.
python infer.py MODEL_DIR assisted replica
python review.py assisted --root replica
python audit_tokens.py MODEL_DIR replica
python evaluate.py --root replica --out replica/results
```

The last command accepts the retained ratings only for **identical worksheets**.
For fresh responses use a separate ratings directory with the same TSV headers
as [primary](scoring/primary.tsv) and [assisted](scoring/assisted.tsv).
Supply reviewers only the shuffled review files and the rubric (without
the expected item mapping). Code each number once in ascending order. Put
the two LF-normalized SHA-256 review hashes in `bound.json` there, keyed by
`primary` and `assisted` as in [the example](scoring/bound.json). Then add
`--ratings PATH_TO_NEW_RATINGS` to the last command. Do not reuse old scores
for new answers. Run `python audit_tokens.py MODEL_DIR` for the retained run.
The worksheets here were coded by the AI assistant, with no independent
human reviewer. Quotations can identify a stimulus despite shuffling.

## Execution record

[Primary manifest](runs/primary/manifest.json) · [Assisted manifest](runs/assisted/manifest.json).
Windows 11, Python 3.12.10, RTX 5070 Ti Laptop GPU, driver 610.91,
PyTorch 2.12.0.dev20260408+cu128, CUDA 12.8, Transformers 5.3.0,
tokenizers 0.22.2, huggingface-hub 1.6.0, safetensors 0.7.0, NumPy 2.4.2.
Local BF16, SDPA, greedy decoding, seed 714, left padding, up to eight
requests per batch and 224 new tokens per item. Four synchronized blind
batches took **34.61 s** of generation (peak PyTorch allocation **7.92 GiB**);
one three-item assisted batch took **7.27 s** (**7.72 GiB**). Excludes model
loading and tokenization. The runner refuses CUDA inference with less than
9.5 GiB free. The [later 14B run](larger/README.md) uses a separate quantized
checkpoint and runner. No CPU inference, external API or training.
Exact output tokens can vary with runtime, batching and hardware.

## Rebuild the film

The release is a **1920 × 1080, 24 fps** English-narrated H.264/AAC MP4 with
open captions. The film quotes short extracts from the saved answers, not a
fresh inference run. It displays the Roman input alongside vertically typeset
Manchu: the Code heading is transcribed, while the sutra sentence and three-word
silver phrase are re-encoded from Roman text. These are not images of the originals.
The separate script comparison starts at **1:35**, and the scores at **1:48**.

Run these commands from this directory on Windows with Node.js, Playwright,
Edge, Mongolian Baiti, Georgia, Segoe UI, Consolas and FFmpeg on PATH where
applicable. The renderer reuses [the series voice and encoder](../script_queue/movie.py).
The recorded build used Kokoro-ONNX 0.7.0, voice `af_heart`, ONNX Runtime 1.32.0
on CPU, NumPy and Pillow. Supply a local Kokoro directory containing
`kokoro-v1.0.onnx` and `voices-v1.0.bin`; no model weights are included.

```sh
node typeset.cjs
python movie.py --voice KOKORO_DIRECTORY
python movie.py --preview
python movie.py --render
```

For an external Playwright installation pass its package path to `typeset.cjs`.
If Kokoro is installed separately, add `--voice-packages PATH` to the voice step.
The preview contact sheet and per-cue audio cache live in ignored `build/`.
The render writes the MP4, cover and SRT here. CPU render and mux took 36.72 s
excluding speech generation, typesetting and inference. The published MP4 has
3,545 frames; SHA-256:
`1c9b262b0150be739e888f44b5e8d2e792c0210c445fe1a9c53c40fa7e5f15c5`.
