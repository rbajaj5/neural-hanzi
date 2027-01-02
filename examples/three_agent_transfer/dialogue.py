"""Pass Bengali voice messages between A, B and C. No gold or peer letters as inputs."""

import argparse
import json
import time
import wave
from pathlib import Path

from protocol import OPTIONS, ROLES, SHA, digest, frame, pool, sha, task
from run import SETTINGS, gpu, server
from score import TRACE, check, id_list, read_trace
from trace_export import NS, _rows, export


def prompts(calls, cases, history):
    first = {r["id"]: r["response"] for r in calls}
    k = next(k for k in cases if len({first[i] for i in id_list(k, "independent")}) > 1)
    for n, role in enumerate("ABCA", 1):
        own = f"{k}-independent-{role}"
        prior = [r for r in history if r["speaker"] != role]
        text = task(cases[k]) + ROLES[role] + f"\nYour original choice: {first[own]}.\n"
        if prior:
            text += (
                "These are automatic transcripts of your peers speaking Bengali. "
                "First, second, third and fourth refer to A, B, C and D. "
                "Check the question yourself. Keep or revise your choice.\n"
            )
            for row in prior:
                text += row["speaker"] + " said: " + row["heard"] + "\n"
        else:
            text += "Open the discussion by announcing your preferred choice.\n"
        text += (
            "Select your Bengali message. Output only its option letter A, B, C or D."
        )
        parents = [own] + [r["id"] for r in prior]
        yield (
            dict(
                id=f"bn-{n}-{role}",
                agent=role,
                stage="speech",
                case=k,
                seed=88910 + n,
                parents=parents,
            ),
            frame(text),
        )


def live(a):
    a.out.mkdir(parents=True, exist_ok=False)
    calls = read_trace(a.root / TRACE)
    bank = json.loads((a.bank / "bank.json").read_text("utf8"))
    cases = pool(a.data)[1]
    check(digest(a.model) == SHA, "wrong checkpoint")
    meta = json.loads((a.root / TRACE).read_text("utf8").splitlines()[0])["meta"][
        "extensions"
    ][NS]
    history, replies = [], []
    settings = dict(before=gpu())
    with (
        server(a, settings) as call,
        wave.open(str(a.out / "bangla.wav"), "wb") as combined,
    ):
        combined.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        check(settings["llama_version"][0] == meta["runtime"], "wrong runtime")
        for n, (rec, prompt) in enumerate(prompts(calls, cases, history), 1):
            ids = call(
                "tokenize", content=prompt, add_special=False, parse_special=True
            )["tokens"]
            t = time.perf_counter()
            out = call(
                "completion",
                prompt=ids,
                grammar="root ::= [ABCD]",
                n_predict=2,
                seed=rec["seed"],
                **SETTINGS,
            )
            ms = round((time.perf_counter() - t) * 1000, 3)
            letter = out["content"]
            check(
                not out.get("truncated")
                and out["tokens_evaluated"] == len(ids)
                and letter in list(OPTIONS),
                "bad reply",
            )
            rec.update(
                response=letter,
                prompt_sha256=sha(prompt),
                input_tokens=len(ids),
                output_tokens=out["tokens_predicted"],
                duration_ms=ms,
            )
            replies.append(rec)
            clip = str(n) + letter
            entry = bank["rows"][clip]
            path = a.bank / (clip + ".wav")
            check(digest(path) == entry["wav_sha256"], "changed PCM")
            with wave.open(str(path), "rb") as w:
                check(w.getparams()[:3] == (1, 2, 16000), "unexpected audio format")
                start = combined.tell()
                combined.writeframes(w.readframes(w.getnframes()))
                combined.writeframes(b"\0\0" * 5600)
            history.append(
                dict(
                    id=rec["id"],
                    speaker=rec["agent"],
                    option=letter,
                    offset_samples=start,
                    **entry,
                )
            )
            print(rec["id"], entry["script"], "=>", entry["heard"], flush=True)
    result = dict(
        case=replies[0]["case"],
        audio_sha256=digest(a.out / "bangla.wav"),
        models=bank["meta"],
        turns=history,
    )
    (a.out / "dialogue.json").write_bytes(
        (json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode()
    )
    export(replies, meta, a.out / "speech.atif.jsonl", [r["id"] for r in calls])


def audit(root, data):
    calls = read_trace(root / TRACE)
    result = json.loads((root / "dialogue.json").read_text("utf8"))
    check(result["audio_sha256"] == digest(root / "bangla.wav"), "audio mismatch")
    doc = [
        json.loads(line)
        for line in (root / "speech.atif.jsonl").read_text("utf8").splitlines()
    ]
    meta = json.loads((root / TRACE).read_text("utf8").splitlines()[0])["meta"][
        "extensions"
    ][NS]
    cases = (
        pool(data)[1]
        if data
        else {
            r["case"]: ("", ("",) * 4, "", "")
            for r in calls
            if r["case"].startswith("t")
        }
    )
    history, replies = [], []
    for n, ((rec, prompt), row) in enumerate(
        zip(prompts(calls, cases, history), result["turns"], strict=True)
    ):
        check(
            rec["id"] == row["id"]
            and rec["agent"] == row["speaker"]
            and rec["case"] == result["case"],
            "turn mismatch",
        )
        ph = doc[3 * n + 1]["trajectory"]["extensions"][NS]["prompt_sha256"]
        if data:
            check(sha(prompt) == ph, "the ASR text does not reproduce this prompt")
        rec.update(
            response=row["option"],
            prompt_sha256=ph,
            **doc[3 * n + 3]["step"]["metrics"],
        )
        replies.append(rec)
        history.append(row)
    check(
        list(_rows(replies, meta, [r["id"] for r in calls])) == doc,
        "speech graph mismatch",
    )
    print("OK: 4 Bengali turns, speech file and trace verified")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    for name in ("data", "bank", "model", "server", "cuda-dir", "out"):
        p.add_argument("--" + name, type=Path)
    args = p.parse_args()
    if args.out:
        live(args)
    else:
        audit(args.root, args.data)
