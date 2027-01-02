"""GPU server adapted from ../manchu_lexical_disambiguation/infer_larger.py."""
import argparse
import json
import os
import re
import secrets
import socket
import subprocess
import time
from contextlib import contextmanager
from http.client import HTTPConnection
from pathlib import Path

from protocol import MODEL, SHA, TEMP, OPTIONS, digest, plan, pool, sha

SLOTS = 1
SETTINGS = {'temperature': TEMP, 'top_k': 40, 'top_p': 0.95, 'min_p': 0.05,
            'repeat_penalty': 1.0, 'stream': False, 'cache_prompt': True}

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
        str(SLOTS * 6144),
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

    log = args.out / "private-server.log"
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


def main():
    parser = argparse.ArgumentParser()
    for name in ('data', 'model', 'server', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--cuda-dir', type=Path)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    if digest(a.model) != SHA:
        raise ValueError('Wrong model')
    dev, test = pool(a.data)
    answers = {}
    stats = {'before': gpu(), 'sources': {k:digest(a.data/k) for k in ('train.csv','laws_de.csv')},
             'files': {k:digest(Path(__file__).with_name(k)) for k in ('protocol.py','run.py')}}
    with server(a, stats) as call, (a.out/'calls.jsonl').open('x',encoding='utf8') as f:
        meta = dict(model=MODEL, model_sha256=SHA, runtime=stats['llama_version'][0], temperature=TEMP)
        (a.out/'meta.json').write_text(json.dumps(meta), encoding='utf8')
        start = time.perf_counter()
        cached = 0
        for rid, stage, key, agent, seed, parents, prompt in plan(dev, test, answers):
            is_lesson = stage == 'teach'
            params = {'n_predict': 128} if is_lesson else {
                'n_predict': 2, 'grammar': 'root ::= [ABCD]'}
            ids = call('tokenize', content=prompt, add_special=False, parse_special=True)['tokens']
            if len(ids)+params['n_predict'] > 6144:
                raise ValueError('Context exhausted')
            t = time.perf_counter()
            out = call('completion', prompt=ids, seed=seed, **params, **SETTINGS)
            ms = round((time.perf_counter()-t)*1000, 3)
            if out.get('truncated') or out['tokens_evaluated'] != len(ids):
                raise ValueError('Input truncated')
            answer = out['content']
            if is_lesson:
                if out['stop_type'] != 'eos' or not answer.strip() or re.search(r'\d|<\||Art\.',answer):
                    raise ValueError('Review lesson privately')
                print('Lesson:', answer, flush=True)
            elif answer not in list(OPTIONS):
                raise ValueError('Choice parse error')
            cached += out['timings'].get('cache_n',0)
            record = dict(id=rid, stage=stage, case=key, agent=agent, seed=seed, parents=parents,
                          prompt_sha256=sha(prompt), response=answer, input_tokens=len(ids),
                          output_tokens=out['tokens_predicted'], duration_ms=ms)
            answers[rid] = answer
            f.write(json.dumps(record)+'\n')
            f.flush()
            if len(answers) % 35 == 4 or len(answers) <= 5:
                print(len(answers), rid, round(time.perf_counter()-start, 2), 'seconds', cached,
                      'cached tokens', flush=True)
        stats.update(cached_tokens=cached, elapsed_s=round(time.perf_counter()-start,3))
    (a.out/'manifest.json').write_text(json.dumps(stats,indent=2)+'\n',encoding='utf8')


if __name__ == '__main__':
    main()
