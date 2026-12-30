"""Replay one frozen arm on the pinned 14B GGUF; never load the answer key."""

import argparse
import hashlib
import json
import os
import platform
import re
import secrets
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from http.client import HTTPConnection
from pathlib import Path

from protocol import digest, dump, inputs, line, sha, validate

SHA = "500a8806e85ee9c83f3ae08420295592451379b4f8cf2d0f41c15dffeb6b81f0"
REV = "530227a7d994db8eca5ab5ced2fb692b614357fd"
STUDY = "da5d3aa6bac73c2116568e53d98d53d54974ba6f878d77f4e84e6147d34ef8b4"
SETTINGS = {
    "n_predict": 224,
    "temperature": 0,
    "seed": 714,
    "stream": False,
    "cache_prompt": False,
    "return_tokens": True,
    "repeat_penalty": 1.0,
}
SLOTS = 4


def chat(prompt):
    return (
        "<|im_start|>user\n" + prompt + "<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def now():
    return datetime.now(timezone.utc).isoformat()


def gpu():
    fields = "name,driver_version,memory.total,memory.free,utilization.gpu"
    values = (
        subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                "0",
                "--query-gpu=" + fields,
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        .strip()
        .split(", ")
    )
    return dict(zip(fields.split(","), values, strict=True))


@contextmanager
def server(args, meta):
    if (
        int(meta["before"]["memory.free"]) < 10240
        or int(meta["before"]["utilization.gpu"]) > 30
    ):
        raise RuntimeError("GPU busy; retry when free")
    env = os.environ.copy()
    if args.cuda_dir:
        lib = args.cuda_dir.resolve()
        env.update(
            PATH=str(lib) + os.pathsep + env["PATH"],
            GGML_BACKEND_PATH=str(lib / "ggml-cuda.dll"),
        )
    exe = str(args.server.resolve())

    def info(option):
        return subprocess.check_output(
            [exe, option], text=True, stderr=subprocess.STDOUT, env=env
        ).strip()

    if "CUDA0" not in info("--list-devices"):
        raise RuntimeError("CUDA backend not loaded")
    meta["llama_version"] = info("--version").splitlines()[-2:]
    opts = [
        "--verbosity",
        "4",
        "--device",
        "CUDA0",
        "--gpu-layers",
        "all",
        "--fit",
        "off",
        "--parallel",
        str(SLOTS),
        "--ctx-size",
        str(SLOTS * 1024),
        "--no-webui",
        "--no-slots",
        "--cache-ram",
        "0",
    ]
    meta["options"] = opts
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    api_key = secrets.token_hex(24)

    def call(method, **body):
        conn = HTTPConnection("127.0.0.1", port, timeout=180)
        try:
            conn.request(
                "POST" if body else "GET",
                "/" + method,
                json.dumps(body) if body else None,
                {
                    "Content-Type": "application/json",
                    "Authorization": "Bearer " + api_key,
                },
            )
            resp = conn.getresponse()
            if resp.status != 200:
                raise OSError(f"{method}: {resp.status}")
            return json.load(resp)
        finally:
            conn.close()

    log = Path("build") / ("llama-" + args.arm + ".log")
    log.parent.mkdir(exist_ok=True)
    with log.open("wb") as fp:
        proc = subprocess.Popen(
            [
                exe,
                "-m",
                str(args.model.resolve()),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--api-key",
                api_key,
                *opts,
            ],
            env=env,
            stdout=fp,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            for _ in range(240):
                if proc.poll() is not None:
                    raise RuntimeError(f"Local server failed; inspect {log}")
                try:
                    if call("health")["status"] == "ok":
                        break
                except OSError:
                    pass
                time.sleep(0.5)
            else:
                raise TimeoutError("Model loading timed out")
            trace = log.read_text("utf8", errors="replace")
            layers = re.search(r"offloaded (\d+)/(\d+) layers to GPU", trace)
            if not layers or layers[1] != layers[2] or int(layers[1]) < 40:
                raise RuntimeError("Full CUDA offload not confirmed; inspect log")
            meta["offload"] = layers[0]
            meta["loaded"] = gpu()
            print(meta["offload"], meta["loaded"], flush=True)
            yield call
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=30)


def infer(row, assisted, call):
    mark = validate(row, assisted)

    def tokens(content, special=False):
        return call(
            "tokenize", content=content, add_special=False, parse_special=special
        )["tokens"]

    content = row["passage"]
    start = content.index("[[") + 2
    end = content.index("]]")
    passage = tokens(content)
    target = tokens(mark)
    # Require exact token boundaries instead of guessing offsets for script characters.
    prefix = tokens(content[:start])
    if (
        passage[: len(prefix) + len(target)] != prefix + target
        or content[start:end] != mark
    ):
        raise ValueError("Token span crosses a highlight boundary")
    prompt = chat(row["prompt"])
    ids = tokens(prompt, True)
    if len(ids) + SETTINGS["n_predict"] > 1024:
        raise ValueError("Would exceed context")
    out = call("completion", prompt=ids, **SETTINGS)
    if out.get("truncated") or out["tokens_evaluated"] != len(ids):
        raise ValueError("Prompt changed")
    generated = out["tokens"]
    answer = out["content"]
    stop_id = None
    if generated and generated[-1] in (151643, 151645) and out["stop_type"] == "eos":
        stop_id = generated.pop()
    decoded = call("detokenize", tokens=generated)["content"]
    if decoded != answer:
        raise ValueError(
            f"Token roundtrip failed: tail={generated[-3:]}, lengths={len(decoded)},{len(answer)}"
        )
    return {
        "id": row["id"],
        "answer": answer,
        "output_ids": generated,
        "output_tokens": len(generated),
        "stop": out["stop_type"],
        "stop_id": stop_id,
        "truncated": out["stop_type"] == "limit",
        "prompt_hash": sha(prompt),
        "prompt_tokens": len(ids),
        "passage_tokens": len(passage),
        "standalone_ids": target,
        "target_ids": target,
        "target_chars": len(mark),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("arm", choices=["primary", "assisted"])
    p.add_argument("--server", type=Path, required=True)
    p.add_argument("--cuda-dir", type=Path)
    p.add_argument("--root", type=Path, default=Path("larger/runs"))
    p.add_argument("--preflight", action="store_true")
    a = p.parse_args()
    path = a.root / a.arm
    if path.exists() or digest("freeze.json") != STUDY:
        raise ValueError("Destination exists or frozen protocol changed")
    rows = inputs(a.arm)
    if a.arm == "assisted" and not (a.root / "primary/manifest.json").is_file():
        raise ValueError("Run the blind arm first")
    with a.model.open("rb") as fp:
        if hashlib.file_digest(fp, "sha256").hexdigest() != SHA:
            raise ValueError("Checkpoint mismatch")
    meta = {
        "model": "Qwen/Qwen3-14B-GGUF",
        "revision": REV,
        "quantization": "Q4_K_M",
        "sha256": SHA,
        "study_hash": STUDY,
        "input_hash": digest("inputs/" + a.arm + ".jsonl"),
        "design_hash": digest("larger/DESIGN.md"),
        "runner_hash": digest(__file__),
        "arm": a.arm,
        "settings": SETTINGS,
        "system_prompt": None,
        "thinking": False,
        "rows": len(rows),
        "started_utc": now(),
        "before": gpu(),
        "python": sys.version,
        "os": platform.platform(),
        "review_order": "review/14b/714/",
        "batches": [],
    }
    with server(a, meta) as call:
        if a.preflight:
            probe = {"passage": "[[test]]"}
            from protocol import pack

            record = infer(pack(probe["passage"], False), False, call)
            print("Non-study transport probe:", record["output_tokens"], record["stop"])
            return
        path.mkdir(parents=True)
        with (
            ThreadPoolExecutor(SLOTS) as pool,
            (path / "answers.jsonl").open("x", encoding="utf8", newline="\n") as fp,
        ):
            for i in range(0, len(rows), SLOTS):
                begin = time.perf_counter()
                group = rows[i : i + SLOTS]
                for record in pool.map(
                    lambda r: infer(r, a.arm == "assisted", call), group
                ):
                    fp.write(line(record))
                fp.flush()
                stats = {
                    "start": i,
                    "size": len(group),
                    "seconds": time.perf_counter() - begin,
                }
                meta["batches"].append(stats)
                print(stats, flush=True)
    meta.update(finished_utc=now(), answers_hash=digest(path / "answers.jsonl"))
    dump(path / "manifest.json", meta)


if __name__ == "__main__":
    main()
