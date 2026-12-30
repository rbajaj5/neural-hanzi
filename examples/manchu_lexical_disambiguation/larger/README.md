# Does a larger Qwen distinguish expiation from commutation?

[Follow-up: require evidence or abstain before playback](../verification/README.md).

[![Qwen3-4B and Qwen3-14B read historical Manchu](cover.png)](https://github.com/rbajaj5/neural-hanzi/releases/download/manchu-comparison-v2/manchu-4b-vs-14b.mp4)

[Watch the narrated comparison (2:35)](https://github.com/rbajaj5/neural-hanzi/releases/download/manchu-comparison-v2/manchu-4b-vs-14b.mp4) · [Captions](manchu-4b-vs-14b.srt) · [Original 4B study](../README.md) · [Sources](../SOURCES.md)

**No, on these three passages.** The 14B model recognized both nouns without a
hint, but guessed that one meant a person and the other a child. The glossary
helped both models find the right word family. Neither explained how suffering
could clear past wrongdoing in the Buddhist passage, or how payment could
replace a punishment in the two legal and fiscal examples.

## What changed?

The same [32 blind prompts](../inputs/primary.jsonl) and [three assisted prompts](../inputs/assisted.jsonl)
were used for each configuration. Only three historical contexts count toward
the main comparison. The other prompts test features such as spelling, script
and missing words. They are not independent historical evidence.

| Configuration | Word family | Grammatical category | Morphology | Specific meaning |
|---|---:|---:|---:|---:|
| 4B blind | 0/3 | 0/3 | 0/3 | 0/3 |
| 14B blind | 0/3 | 2/3 | 1/3 | 0/3 |
| 4B with glossary | 3/3 | 2/3 | 0/3 | 0/3 |
| 14B with glossary | 3/3 | 2/3 | 0/3 | 0/3 |

| Passage | 14B blind reading | 14B with glossary | Missing relation |
|---|---|---|---|
| Diamond Sutra, section 16 | Person | Ransom | Present suffering and past wrongdoing |
| Great Qing Code, *joolibure erun* | The man is sleeping | The ransom was paid | Payment in place of punishment |
| Shen Qiliang, silver example | A child raised by its mother | The ransom was paid with silver | Checking silver paid in lieu of a penalty |

These are condensed readings. Inspect the [blind responses](runs/primary/review.jsonl)
(29, 31, 15) and [assisted responses](runs/assisted/review.jsonl) (2, 1, 3), in table order.
All three assisted 14B replies said “No uncertainty.” That is generated wording,
not a measured probability. A reviewer should ask which words support the
proposed reading, especially when the prompt already supplied the gloss.

Swapping *joligan* and *jooligan* changed the 14B guesses in both noun contexts,
without recovering either meaning. Neither model passed the paired sutra/Code
contrast, with or without assistance. A generic ransom gloss does not count as
a contextual match under the [original rubric](../HYPOTHESES.md).

[Item scores](results/items.csv) · [Paired counts](results/summary.json) · [Design](DESIGN.md) ·
[Blind ratings](scoring/primary.tsv) · [Assisted ratings](scoring/assisted.tsv)

## Scope and execution

This follow-up reuses the original 4B results. The 14B responses were coded by
the AI assistant from reshuffled, answer-only worksheets before joining the key.
The assistant had seen the earlier results, and some replies identify their
passages. The readings and ratings need independent Manchu specialist review.
This is not a population estimate or a controlled test of parameter count.
The 4B Instruct-2507 model uses BF16 and Transformers; the 14B run uses Q4_K_M
and llama.cpp. Post-training, chat framing and batching also differ.

The 14B runs used an RTX 5070 Ti Laptop GPU on Windows 11, driver 610.91,
Python 3.12.10 and llama.cpp build `59b716523`. Both logs reported 41/41 layers
offloaded to CUDA. Separate local processes, up to four concurrent requests,
greedy decoding, seed 714, no thinking, 224 new tokens maximum, no truncated
answers. [Blind batches](runs/primary/manifest.json) took 41.79 s and the
[assisted batch](runs/assisted/manifest.json) 7.46 s, excluding model load but
including tokenization and local requests. The original 4B generation timer
excluded tokenization, so do not use these times as a speed comparison.

## Reproduce

From `examples/manchu_lexical_disambiguation`, rerun the audit without a model:

```sh
python evaluate.py --root larger/runs --ratings larger/scoring --out build14-check
python -m unittest -v test_larger
```

For new inference supply the [pinned Q4_K_M checkpoint](https://huggingface.co/Qwen/Qwen3-14B-GGUF/tree/530227a7d994db8eca5ab5ced2fb692b614357fd),
a compatible llama-server executable and the directory containing `ggml-cuda.dll`.
Use fresh output paths. The [runner](../infer_larger.py) checks the checkpoint
hash, CUDA availability, free memory and GPU load. It binds only to loopback.

```sh
python infer_larger.py MODEL.gguf primary --server LLAMA_SERVER_EXE --cuda-dir CUDA_DIR --root replica14
python review.py primary --root replica14
# Rate the blind worksheet before running the assisted prompts.
python infer_larger.py MODEL.gguf assisted --server LLAMA_SERVER_EXE --cuda-dir CUDA_DIR --root replica14
python review.py assisted --root replica14
python evaluate.py --root replica14 --ratings larger/scoring --out replica14/results
```

The final command accepts the saved ratings only for byte-identical worksheets.
For different outputs, rate both anew using the same rubric, TSV layout and
`bound.json` with the SHA-256 of each new review file. Point `--ratings` to
that separate directory. Do not overwrite the published ratings.

Use the [original movie prerequisites](../README.md#rebuild-the-film) for the
[comparison renderer](../compare_movie.py). It reads the saved answers.

```sh
node typeset.cjs
python compare_movie.py --voice KOKORO_DIRECTORY
python compare_movie.py --preview
python compare_movie.py --render
```

The 1,920 × 1,080 H.264/AAC release has 3,719 frames at 24 fps. Rendering and
muxing took 42.63 s, excluding narration generation, typesetting and inference.
MP4 SHA-256: `e0d8c9bfc1a9d9032d549cd044ba0877c0ac9b3d5b322d76310908ccffa4c7af`.
