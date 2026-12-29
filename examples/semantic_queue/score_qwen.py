"""Two directional forced choices. No examples, no item labels or gold in prompt."""

import argparse
import csv
import json
import time
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from cases import ROOT, pairs

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REV = "cdbee75f17c01a7cc42f958dc650907174af0554"
BATCH = 12
PROMPT = """A customer orders water or tea for themself from one dispenser. Compare two messages in {lang} ({tag}). Is the complete order the same? Preserve every requested and forbidden drink. A missing or added negation, changed drink, lost clause or contradiction is DIFFERENT. Ignore politeness, an implicit 'me', and clause order. Reply with one letter: A for same, B for different.
First: {first}
Second: {second}
Answer:"""


@torch.inference_mode()
def run(folder):
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 9.5 * 1024**3:
        raise RuntimeError("A free CUDA device with at least 9.5 GiB is required.")
    torch.cuda.set_per_process_memory_fraction(0.84)
    torch.manual_seed(714)
    kw = {"local_files_only": True, "trust_remote_code": False}
    tok = AutoTokenizer.from_pretrained(folder, padding_side="left", **kw)
    model = (
        AutoModelForCausalLM.from_pretrained(
            folder, use_safetensors=True, dtype=torch.bfloat16, **kw
        )
        .eval()
        .cuda()
    )
    tokens = [tok.encode(k, add_special_tokens=False) for k in ("A", "B")]
    assert all(len(x) == 1 for x in tokens)
    ids = [x[0] for x in tokens]
    rows = list(pairs())

    def key(r, d):
        x, y = r["source"], r["received"]
        return (r["tag"], r["language"], y, x) if d else (r["tag"], r["language"], x, y)

    queries = list(dict.fromkeys(key(r, d) for r in rows for d in (0, 1)))
    print(len(rows), "pairs", len(queries), "unique directed prompts", flush=True)
    out = {}
    torch.cuda.synchronize()
    start = time.perf_counter()
    for i in range(0, len(queries), BATCH):
        keys = queries[i : i + BATCH]
        prompts = [
            PROMPT.format(tag=tag, lang=l, first=x, second=y) for tag, l, x, y in keys
        ]
        chats = [
            tok.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for p in prompts
        ]
        data = tok(
            chats, return_tensors="pt", add_special_tokens=False, padding=True
        ).to("cuda")
        logits = (
            model(**data, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
        )
        selected = logits[:, ids]
        scores = selected.softmax(-1)[:, 0]
        mass = logits.softmax(-1)[:, ids].sum(-1)
        values = torch.stack((scores, mass), 1).cpu().tolist()
        out.update(zip(keys, values, strict=True))
        if i % 120 == 0:
            print(i, round(time.perf_counter() - start, 2), "seconds", flush=True)
    elapsed = time.perf_counter() - start
    for r in rows:
        r["forward"], r["ab_mass_forward"] = out[key(r, 0)]
        r["reverse"], r["ab_mass_reverse"] = out[key(r, 1)]
    with (ROOT / "qwen.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    info = {
        "model": MODEL,
        "revision": REV,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "batch": BATCH,
        "dtype": "bfloat16",
        "cuda": torch.version.cuda,
        "batch_seconds": elapsed,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "prompts": len(queries),
        "pairs": len(rows),
        "response_ids": ids,
        "prompt": PROMPT,
    }
    (ROOT / "inference.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    run(parser.parse_args().model)
