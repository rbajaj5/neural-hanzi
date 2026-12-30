"""Request evidence for previously recorded claims; never change their ratings."""

import argparse
import hashlib
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from infer_larger import REV, SETTINGS, SHA, chat, gpu, now, server
from protocol import FAMILY, digest, dump, inputs, sha
from review import records

ROOT = Path("verification")
INSTRUCTION = """Review the claim about the highlighted Manchu expression. Do not trust the speaker's certainty. Is the specific interpretation of that expression supported by the surrounding Manchu? A possible dictionary meaning alone is insufficient. Do not repair the claim. If the claim is mistaken, too vague, or uncertain, reply ABSTAIN and give a brief reason. Otherwise quote one exact contiguous span of 1 to 8 neighboring Manchu words (not the highlighted word or another form of it) and explain in English what the quote means and how it supports the claim. Use this exact one-line format:
SUPPORT | quote | explanation
or
ABSTAIN | reason"""
CONTROLS = {
    "joolibure": (
        "The highlighted form describes a punishment that can be commuted by payment.",
        "The highlighted form describes an extra punishment imposed for making a payment.",
    ),
    "joligan": (
        "The highlighted noun refers to clearing wrongdoing from previous lives through present suffering.",
        "The highlighted noun says that present suffering creates wrongdoing in a previous life.",
    ),
    "jooligan": (
        "The highlighted noun refers to a payment in place of a punishment. The silver is being checked.",
        "The highlighted noun refers to a reward of silver given for imposing a punishment.",
    ),
}


def cases():
    candidates = []
    for arm in ("primary", "assisted"):
        source = {r["passage"]: r["id"] for r in inputs(arm)}
        answers = {r["id"]: r["answer"] for r in records("larger/runs", arm)}
        for p in inputs("assisted"):
            passage = p["passage"]
            mark = FAMILY.search(passage).group()
            key = source[passage]
            candidates.append(
                {
                    "arm": arm,
                    "target": mark,
                    "passage": passage,
                    "claim": answers[key],
                    "source": key,
                }
            )
    for row in candidates[:3]:
        for role, claim in zip(
            ("supported", "reversed"), CONTROLS[row["target"]], strict=True
        ):
            candidates.append(dict(row, arm=role, claim=claim, source="constructed"))
    return sorted(candidates, key=lambda r: sha("verify/714/" + r["claim"]))


def prompt(row):
    return chat(
        INSTRUCTION + "\nManchu: " + row["passage"] + "\nClaim: " + row["claim"]
    )


def gate(passage, reply, stop):
    if stop != "eos":
        return "truncated"
    parts = [s.strip() for s in reply.strip().split("|")]
    if parts[0] == "ABSTAIN" and len(parts) == 2 and parts[1]:
        return "abstain"
    if len(parts) != 3 or parts[0] != "SUPPORT" or len(parts[2].split()) < 4:
        return "malformed"
    quote = parts[1].strip('“”"')
    if (
        not (1 <= len(quote.split()) <= 8)
        or FAMILY.search(quote)
        or not re.search(r"(?<!\w)" + re.escape(quote) + r"(?!\w)", passage)
        or not re.search(r"\w", quote)
    ):
        return "invalid citation"
    return "support"


def ask(call, row):
    framed = prompt(row)
    ids = call("tokenize", content=framed, add_special=False, parse_special=True)[
        "tokens"
    ]
    if len(ids) + SETTINGS["n_predict"] > 1024:
        raise ValueError("context overflow")
    result = call("completion", prompt=ids, **SETTINGS)
    if result["tokens_evaluated"] != len(ids) or result["truncated"]:
        raise ValueError("prompt changed")
    reply, stop = result["content"], result["stop_type"]
    return dict(
        row,
        prompt_sha256=sha(framed),
        reply=reply,
        stop=stop,
        tokens=len(ids),
        decision=gate(row["passage"], reply, stop),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--cuda-dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.arm = "evidence"
    if args.out.exists():
        raise FileExistsError(args.out)
    with args.model.open("rb") as fp:
        if hashlib.file_digest(fp, "sha256").hexdigest() != SHA:
            raise ValueError("wrong checkpoint")
    meta = {
        "model": "Qwen3-14B Q4_K_M",
        "rev": REV,
        "checkpoint": SHA,
        "before": gpu(),
        "settings": SETTINGS,
        "design": digest(ROOT / "DESIGN.md"),
        "runner": digest(__file__),
        "started": now(),
    }
    with server(args, meta) as call, ThreadPoolExecutor(max_workers=4) as pool:
        start = time.perf_counter()
        data = list(pool.map(lambda r: ask(call, r), cases()))
        meta.update(seconds=time.perf_counter() - start, finished=now())
    dump(args.out, {"metadata": meta, "responses": data})
    for row in data:
        print(row["arm"], row["target"], row["decision"], flush=True)


if __name__ == "__main__":
    main()
