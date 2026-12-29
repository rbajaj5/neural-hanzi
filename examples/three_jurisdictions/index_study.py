"""Matched constitutional retrieval with multilingual E5 on CUDA."""

import argparse
import csv
import hashlib
import io
import json
import re
import time
import zipfile
from pathlib import Path

import torch
import transformers
from transformers import AutoModel, AutoTokenizer

from model_files import FOLDER, MODEL, REV
from sources import BUILD, ROOT, URL, verify

COUNTRIES = ("CH", "DE", "NL")


def write(name, rows):
    with (ROOT / name).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def swiss(path):
    with zipfile.ZipFile(path) as z:
        buf = z.read("laws_de.csv")
    out = {}
    for row in csv.DictReader(io.StringIO(buf.decode("utf-8-sig"))):
        m = re.fullmatch(r"Art\. (\d+)([a-z]?)(?: Abs\. [\w]+)? BV", row["citation"])
        if m and 7 <= int(m[1]) <= 36:
            out.setdefault(m[1] + m[2], []).append(
                re.sub(r"^\d+ ", "", row["text"].strip())
            )
    assert set(out) >= {str(i) for i in range(7, 37)} | {"29a"}
    return {k: " ".join(v) for k, v in out.items()}, hashlib.sha256(buf).hexdigest()


def tasks():
    with (ROOT / "tasks.csv").open(encoding="utf8") as f:
        return [
            {**row, "wording": kind, "q": row[kind]}
            for row in csv.DictReader(f)
            for kind in ("plain", "scenario")
        ]


def encode(strings, model, tok):
    embeds = []
    for start in range(0, len(strings), 16):
        x = tok(
            strings[start : start + 16],
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to("cuda")
        mask = x.attention_mask.unsqueeze(-1).float()
        states = model(**x).last_hidden_state
        embeds.append(
            torch.nn.functional.normalize((states * mask).sum(1) / mask.sum(1), dim=1)
        )
    return torch.cat(embeds)


def retrieval(q, d, owners, article_ids, targets):
    # targets [Q, intended country]. Scores have no access to labels.
    all_scores = q @ d.T
    article_scores = torch.full((len(q), len(owners)), float("-inf"), device=q.device)
    article_scores.scatter_reduce_(
        1, article_ids[None].expand(len(q), -1), all_scores, "amax"
    )
    scores = article_scores[:, None, :].masked_fill(
        owners[None, None, :] != torch.arange(3, device=q.device)[None, :, None],
        -torch.inf,
    )
    idx = scores.argsort(-1, descending=True)
    best = idx[:, :, 0]
    pooled = article_scores.argmax(1)
    ranks = (idx == targets[:, :, None]).long().argmax(-1) + 1
    exact = targets[:, :, None] == best[:, None, :]
    return best, pooled, ranks, exact, article_scores


@torch.inference_mode()
def main(path):
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 3 * 1024**3:
        raise RuntimeError("Free CUDA GPU with 3 GiB required")
    torch.cuda.set_per_process_memory_fraction(0.45)
    torch.backends.cuda.matmul.allow_tf32 = False
    docs = json.loads((BUILD / "articles.json").read_text(encoding="utf8"))
    docs["CH"], checksum = swiss(path)
    verify(docs)
    assert len(docs["DE"]) == 26 and len(docs["NL"]) == 23
    start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(FOLDER, local_files_only=True)
    model = (
        AutoModel.from_pretrained(FOLDER, use_safetensors=True, local_files_only=True)
        .eval()
        .cuda()
    )
    queries = tasks()
    rows = []
    passages = []
    owners = []
    article_ids = []
    keys = []
    for ci, country in enumerate(COUNTRIES):
        for key, txt in sorted(docs[country].items()):
            assert len(txt) > 20 and not re.search("【|】|Input|Permanente link", txt)
            words = txt.split()
            pieces = []
            for i in range(0, len(words), 110):
                pieces.append("passage: " + " ".join(words[i : i + 144]))
                if i + 144 >= len(words):
                    break
            rows.append(
                {
                    "country": country,
                    "article": key,
                    "chunks": len(pieces),
                    "words": len(words),
                    "sha256": hashlib.sha256(txt.encode()).hexdigest(),
                }
            )
            article_ids.extend([len(keys)] * len(pieces))
            keys.append(country + ":" + key)
            owners.append(ci)
            passages.extend(pieces)
    assert len(keys) == len(set(keys))
    ids = torch.tensor(article_ids, device="cuda")
    owner = torch.tensor(owners, device="cuda")
    gold = torch.tensor(
        [[keys.index(c + ":" + r[c]) for c in COUNTRIES] for r in queries],
        device="cuda",
    )
    dq = encode(["query: " + r["q"] for r in queries], model, tokenizer)
    dd = encode(passages, model, tokenizer)
    outs = retrieval(dq, dd, owner, ids, gold)
    best, pool, ranks, hits, sim = [t.cpu() for t in outs]
    cpu = retrieval(dq.cpu(), dd.cpu(), owner.cpu(), ids.cpu(), gold.cpu())
    for x, y in zip(outs, cpu, strict=True):
        torch.testing.assert_close(x.cpu(), y, rtol=1e-5, atol=1e-5)
    assert hits.shape == (len(queries), 3, 3)
    assert not hits[:, ~torch.eye(3, dtype=torch.bool)].any()
    ranked = []
    cube = []
    for i, r in enumerate(queries):
        for c, country in enumerate(COUNTRIES):
            common = {"q": i, "topic": r["topic"], "wording": r["wording"]}
            ranked.append(
                {
                    **common,
                    "country": country,
                    "target": keys[int(gold[i, c])],
                    "predicted": keys[int(best[i, c])],
                    "rank": int(ranks[i, c]),
                    "score": float(sim[i, best[i, c]]),
                    "pooled": keys[int(pool[i])],
                }
            )
            for j, searched in enumerate(COUNTRIES):
                cube.append(
                    {
                        **common,
                        "intended": country,
                        "searched": searched,
                        "target": keys[int(gold[i, c])],
                        "answer": keys[int(best[i, j])],
                        "hit": int(hits[i, c, j]),
                    }
                )
    write("documents.csv", rows)
    write("rankings.csv", ranked)
    write("tensor.csv", cube)
    meta = {
        "countries": COUNTRIES,
        "per_collection": {c: len(docs[c]) for c in COUNTRIES},
        "chunks": len(passages),
        "sha256_laws_de": checksum,
        "sources": URL,
        "tensor": list(hits.shape),
        "model": MODEL,
        "revision": REV,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": torch.cuda.get_device_name(),
        "cuda": torch.version.cuda,
        "peak_memory_bytes": torch.cuda.max_memory_allocated(),
        "cpu_rank_match": True,
        "retrieval_seconds": round(time.perf_counter() - start, 3),
    }
    (ROOT / "retrieval.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(meta)
    print(
        "exact routed top 1, top 3",
        (ranks == 1).sum(0),
        (ranks <= 3).sum(0),
        "pool",
        int((gold.cpu() == pool[:, None]).sum()),
    )
    print("detention", ranked[:3])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kaggle_zip", type=Path)
    main(p.parse_args().kaggle_zip)
