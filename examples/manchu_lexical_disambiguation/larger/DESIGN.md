# Before inference: a second Qwen configuration

Use the original [frozen prompt files and rubric](../HYPOTHESES.md) without edits.
The same three source anchors, not the 35 variants, define the comparison. Pair the
same IDs across models. Keep the dictionary condition separate and later. Score all
answers, including any that hit the generation limit. Count the religious vs legal
contrast only when **both** the extended sutra reading and Code heading are correct.
Also report the same-category contrast to the fiscal noun and spelling crossovers.
Neither generic payment nor a source guess is a hit.

Hardware available: an RTX 5070 Ti Laptop GPU, **not a DGX Spark**.
Use [Qwen3-14B, official Q4_K_M GGUF](https://huggingface.co/Qwen/Qwen3-14B-GGUF/tree/530227a7d994db8eca5ab5ced2fb692b614357fd)
via a private loopback llama.cpp process, closing it after each arm. Verify checkpoint
hash and require all transformer layers on CUDA. No training or cloud inference.
Use the [non-thinking assistant prefix](https://huggingface.co/Qwen/Qwen3-14B/blob/main/tokenizer_config.json)
with no system message, unchanged user content, no conversation history, seed 714,
greedy decoding, 224 new tokens maximum. Match the original decoding choice, not
the vendor's preferred sampling parameters. Different post-training, precision,
chat framing, engine and batching preclude a size-only inference.

Use response-only worksheets with a new permutation for rating. Score before joining
the key, flag hedging and unsupported historical claims separately. This is a follow-up,
not a new preregistration. The analyst has seen the 4B results; no claim of independent
specialist blinding or population inference.
