"""Create a response-only worksheet; keep this mapping away from the reviewer."""

import argparse
import json
from pathlib import Path

from protocol import digest, inputs, line, sha


def records(root, arm):
    folder = Path(root) / arm
    file = folder / "answers.jsonl"
    manifest = json.loads((folder / "manifest.json").read_text("utf8"))
    if (
        digest(file) != manifest["answers_hash"]
        or manifest["study_hash"] != digest("freeze.json")
        or manifest["input_hash"] != digest("inputs/" + arm + ".jsonl")
        or manifest["arm"] != arm
    ):
        raise ValueError("Manifest mismatch")
    raw = [json.loads(row) for row in file.read_text("utf8").splitlines()]
    for src, ans in zip(inputs(arm), raw, strict=True):
        if src["id"] != ans["id"] or ans["output_tokens"] != len(ans["output_ids"]):
            raise ValueError("Damaged record")
    salt = manifest.get("review_order", "review/714/")
    return sorted(raw, key=lambda r: sha(salt + r["id"]))


def worksheet(root, arm):
    return "".join(
        line({"number": n, "answer": r["answer"]})
        for n, r in enumerate(records(root, arm), 1)
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=["primary", "assisted"])
    ap.add_argument("--root", default="runs")
    args = ap.parse_args()
    with (Path(args.root) / args.arm / "review.jsonl").open(
        "x", encoding="utf8", newline="\n"
    ) as fp:
        fp.write(worksheet(args.root, args.arm))
