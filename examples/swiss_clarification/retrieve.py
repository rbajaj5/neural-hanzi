"""Offline Kaggle retrieval, via the local Omnilex orchestrator and CUDA citation voting."""

import argparse
import csv
import hashlib
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import sklearn
import torch
import transformers
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import KFold
from transformers import AutoModel, AutoTokenizer

from data_check import ROOT, fingerprint, load

SCOPE = {
    "raw": "",
    "CH": "Jurisdiction: Switzerland | ",
    "DE": "Jurisdiction: Germany | ",
    "NL": "Jurisdiction: Netherlands | ",
}
FOLDS = 5
CV_SEED = 87729
BACKENDS = ("tfidf", "hybrid")


def save(name, rows):
    with (ROOT / name).open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def attach(rag):
    sys.path.insert(0, str(rag / "src"))
    from omnilex.agentic.agents import (
        DecompositionAgent,
        RepairAgent,
        SupplementaryRewriteAgent,
        SupportiveLawAgent,
    )
    from omnilex.agentic.orchestrator import MASOrchestrator, ThresholdingConfig
    from omnilex.agentic.planner import HeuristicPlanner
    from omnilex.agentic.types import Candidate
    from omnilex.evaluation.metrics import citation_f1, macro_f1

    agents = [
        a()
        for a in (
            DecompositionAgent,
            SupplementaryRewriteAgent,
            SupportiveLawAgent,
            RepairAgent,
        )
    ]

    def orchestrator(retriever):
        return MASOrchestrator(
            HeuristicPlanner(max_iters=3),
            {a.name: a for a in agents},
            retriever,
            ThresholdingConfig(top_k_cap=30, score_threshold=0.0),
            per_variant_topn=30,
        )

    return agents, orchestrator, Candidate, citation_f1, macro_f1


def checked_data(path):
    audit = json.loads((ROOT / "data_audit.json").read_text())
    with zipfile.ZipFile(path) as f:
        for name, digest in audit["sha256"].items():
            assert hashlib.sha256(f.read(name + ".csv")).hexdigest() == digest
    valid = ROOT / "build" / "valid.json"
    assert fingerprint(valid) == audit["cache_sha256"]
    return load(path), set(json.loads(valid.read_text()))


def variants(agents, tests):
    # Materialize all possible branches for batching. The actual planner
    # still decides which of these retrieved lists to consume at run time.
    return list(
        dict.fromkeys(
            v.text
            for _, question, _ in tests
            for prefix in SCOPE.values()
            for agent in agents
            for v in agent.generate(prefix + question, {})
        )
    )


@torch.inference_mode()
def embed(texts, model_dir):
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = (
        AutoModel.from_pretrained(
            model_dir, local_files_only=True, use_safetensors=True
        )
        .eval()
        .cuda()
    )
    blocks = []
    for i in range(0, len(texts), 64):
        x = tokenizer(
            texts[i : i + 64],
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        ).to("cuda")
        states = model(**x).last_hidden_state
        mask = x.attention_mask[..., None].float()
        vec = (states * mask).sum(1) / mask.sum(1).clamp_min(1)
        blocks.append(torch.nn.functional.normalize(vec, dim=1))
    return torch.cat(blocks)


def dense(x):
    return torch.from_numpy(x.toarray()).cuda()


def matrix(train, valid):
    # Only training-fold labels may enter the index. The cache just tests
    # exact corpus membership of each of those labels.
    names = sorted(set().union(*(r[2] for r in train)) & valid)
    ids = {k: i for i, k in enumerate(names)}
    y = np.zeros((len(train), len(names)), dtype=np.float32)
    for i, (_, _, g) in enumerate(train):
        for c in g:
            if c in ids:
                y[i, ids[c]] = 1
    return torch.from_numpy(y).cuda(), names


def vote(sim, y):
    # Stable ties: training row order then lexical citation ID.
    idx = torch.argsort(sim, dim=1, descending=True, stable=True)[:, :20]
    weights = sim.gather(1, idx)
    sparse = torch.zeros_like(sim).scatter_(
        1, idx, torch.where(weights >= 0.01, weights, 0)
    )
    votes = sparse @ y
    best = torch.argsort(votes, dim=1, descending=True, stable=True)[:, :30]
    return best, votes.gather(1, best)


class Retriever:
    def __init__(self, candidate, texts, names, indices, weights):
        self.candidate = candidate
        self.lookup = {q: i for i, q in enumerate(texts)}
        self.names = names
        self.indices = indices
        self.weights = weights

    def retrieve(self, text, topn):
        row = self.lookup[text]
        return [
            self.candidate(self.names[i], "", "unknown", float(w), "vote", text, "cuda")
            for i, w in zip(
                self.indices[row, :topn], self.weights[row, :topn], strict=True
            )
            if w > 0
        ]


def train_folds(data):
    train = data["train"]
    yield "val", 0, train, data["val"]
    for fold, (a, b) in enumerate(
        KFold(n_splits=FOLDS, shuffle=True, random_state=CV_SEED).split(train), 1
    ):
        yield "cv", fold, [train[i] for i in a], [train[i] for i in b]


@torch.inference_mode()
def experiment(archive, rag, model_dir):
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 3 * 1024**3:
        raise RuntimeError("Need at least 3 GiB free on CUDA")
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(0.49)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(55)
    data, valid = checked_data(archive)
    agents, make, candidate, score, macro = attach(rag)
    original = [q for _, q, _ in data["train"]]
    all_texts = list(
        dict.fromkeys(original + variants(agents, data["train"] + data["val"]))
    )
    ids = {s: i for i, s in enumerate(all_texts)}
    tic = time.perf_counter()
    print("Embedding", len(all_texts), "unique inputs", flush=True)
    emb = embed(all_texts, model_dir)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - tic
    print("Embedded", emb.shape, "in", round(elapsed, 2), "s", flush=True)

    def vectors(strings):
        return emb[torch.tensor([ids[s] for s in strings], device="cuda")]

    results = []
    for split, fold, train, tests in train_folds(data):
        assert not {q for _, q, _ in train} & {q for _, q, _ in tests}
        if any(x in valid for x in ("", None)):
            raise ValueError("Empty citation in membership cache")
        query = variants(agents, tests)
        fit = [q for _, q, _ in train]
        tf = TfidfVectorizer(
            max_features=20000,
            ngram_range=(1, 2),
            sublinear_tf=True,
            strip_accents="unicode",
            dtype=np.float32,
        )
        bank = dense(tf.fit_transform(fit))
        feat = tf.transform(query)
        dense_bank = vectors(fit)
        y, names = matrix(train, valid)
        batches = {k: [] for k in BACKENDS}
        for pos in range(0, len(query), 512):
            lexical = dense(feat[pos : pos + 512]) @ bank.T
            semantic = vectors(query[pos : pos + 512]) @ dense_bank.T
            for k, sim in zip(
                BACKENDS, [lexical, 0.5 * (lexical + semantic)], strict=True
            ):
                batches[k].append(vote(sim, y))
        for k in BACKENDS:
            ind, val = (
                torch.cat(v).cpu().numpy() for v in zip(*batches[k], strict=True)
            )
            orch = make(Retriever(candidate, query, names, ind, val))
            for tag, prefix in SCOPE.items():
                predictions = []
                scores = []
                for i, (_, q, gold) in enumerate(tests):
                    pred, state = orch.run(prefix + q)
                    assert set(pred) <= valid and len(set(pred)) == len(pred) <= 30
                    predictions.append(pred)
                    s = score(pred, list(gold))
                    tp = len(set(pred) & gold)
                    assert abs(s["f1"] - 2 * tp / (len(pred) + len(gold))) < 1e-10
                    scores.append(s["f1"])
                    # Publish only local row numbers and counts, not text, IDs or targets.
                    results.append(
                        {
                            "split": split,
                            "fold": fold,
                            "row": i,
                            "backend": k,
                            "scope": tag,
                            "gold": len(gold),
                            "reachable": len(gold.intersection(names)),
                            "predicted": len(pred),
                            "hits": tp,
                            **s,
                            "variants": len(state.variants),
                        }
                    )
                agg = macro(predictions, [list(g) for _, _, g in tests])
                assert abs(agg["macro_f1"] - np.mean(scores)) < 1e-10
        print(
            split,
            fold,
            len(tests),
            len(names),
            round(time.perf_counter() - tic, 2),
            flush=True,
        )
    save("counts.csv", results)
    for split in ["val", "cv"]:
        for k in BACKENDS:
            print(
                split,
                k,
                [
                    (
                        tag,
                        round(
                            np.mean(
                                [
                                    r["f1"]
                                    for r in results
                                    if r["split"] == split
                                    and r["backend"] == k
                                    and r["scope"] == tag
                                ]
                            ),
                            6,
                        ),
                    )
                    for tag in SCOPE
                ],
            )
    info = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "cv_seed": CV_SEED,
        "peak_torch_bytes": torch.cuda.max_memory_allocated(),
        "scopes": SCOPE,
        "inputs": len(all_texts),
        "model": "sentence-transformers/all-MiniLM-L6-v2",
        "model_sha256": fingerprint(model_dir / "model.safetensors"),
        "encoder_seconds": round(elapsed, 3),
        "experiment_seconds": round(time.perf_counter() - tic, 3),
        "sources": {
            s: fingerprint(rag / "src" / "omnilex" / s)
            for s in [
                "agentic/" + f + ".py"
                for f in ["planner", "agents", "orchestrator", "types"]
            ]
            + ["evaluation/metrics.py"]
        },
    }
    (ROOT / "run.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("archive", "rag", "minilm"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    experiment(args.archive, args.rag, args.minilm)
