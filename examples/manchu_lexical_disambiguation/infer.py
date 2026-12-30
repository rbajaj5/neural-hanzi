"""Offline inference, one arm per process. No evaluator, corpus, or answer key imported."""
import argparse
import importlib.metadata as packages
import os
from pathlib import Path
import platform
import subprocess
import time
import sys
from datetime import datetime, timezone
from protocol import digest, dump, inputs, line, validate, sha
from verify_checkpoint import verify

os.environ.update(HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('snapshot', type=Path)
    ap.add_argument('arm', choices=['primary', 'assisted'])
    ap.add_argument('dest', type=Path)
    a = ap.parse_args()
    rows = inputs(a.arm)
    if a.arm == 'assisted' and not (a.dest / 'primary' / 'manifest.json').is_file():
        raise ValueError('Complete primary inference first')
    path = a.dest / a.arm
    if path.exists():
        raise FileExistsError('Choose a fresh destination')
    spec = verify(a.snapshot)
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 9.5 * 1024**3:
        raise RuntimeError('CUDA unavailable or busy; not running')
    torch.cuda.set_per_process_memory_fraction(.84)
    torch.manual_seed(714)
    gpu = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info()
    driver = subprocess.check_output(['nvidia-smi', '--query-gpu=driver_version',
                                      '--format=csv,noheader'], text=True).splitlines()[0]
    start = datetime.now(timezone.utc).isoformat()
    kw = dict(local_files_only=True, trust_remote_code=False)
    tok = AutoTokenizer.from_pretrained(a.snapshot, padding_side='left', **kw)
    model = AutoModelForCausalLM.from_pretrained(
        a.snapshot, use_safetensors=True, dtype=torch.bfloat16, **kw).eval().cuda()
    size = 8
    gen = dict(do_sample=False, max_new_tokens=224, pad_token_id=tok.pad_token_id,
               disable_compile=True, top_k=50, top_p=1., temperature=1.)
    env = dict(model=spec['model'], revision=spec['revision'], checkpoint_verified=True,
               study_hash=digest('freeze.json'), input_hash=digest(f'inputs/{a.arm}.jsonl'),
               started_utc=start, arm=a.arm, device=gpu.name, capability=[gpu.major, gpu.minor],
               sm=gpu.multi_processor_count, free_bytes=free, total_bytes=total, driver=driver,
               python=sys.version, os=platform.platform(), machine=platform.machine(),
               cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
               versions={k: packages.version(k) for k in ('torch','transformers','tokenizers',
                         'huggingface-hub','safetensors','numpy','accelerate','regex') if
                         any(d.name.lower() == k for d in packages.distributions())},
               seed=714, dtype=str(model.dtype), attention=model.config._attn_implementation,
               settings=gen, tokenizer=type(tok).__name__, template_hash=sha(tok.chat_template),
               batch=size, rows=len(rows), batches=[])
    path.mkdir(parents=True)
    stops = model.generation_config.eos_token_id
    if isinstance(stops, int):
        stops = [stops]
    with (path / 'answers.jsonl').open('x', encoding='utf8', newline='\n') as fp, torch.inference_mode():
        for i in range(0, len(rows), size):
            batch = rows[i:i+size]
            chats = [tok.apply_chat_template([{'role':'user', 'content':r['prompt']}],
                     tokenize=False, add_generation_prompt=True) for r in batch]
            args = tok(chats, add_special_tokens=False, padding=True, return_tensors='pt').to('cuda')
            width = args.input_ids.size(1)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = model.generate(**args, **gen)[:, width:]
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            env['batches'].append(dict(start=i, size=len(batch), seconds=elapsed,
                                       padded_input_tokens=width, steps=out.size(1)))
            for j, (r, ids) in enumerate(zip(batch, out.tolist(), strict=True)):
                stop = next((k for k,x in enumerate(ids) if x in stops), len(ids))
                mark = validate(r, a.arm == 'assisted')
                pieces = tok.encode(mark, add_special_tokens=False)
                pt = tok(r['passage'], add_special_tokens=False, return_offsets_mapping=True)
                left = r['passage'].index('[[')+2
                overlap = [x for x,(l,h) in zip(pt.input_ids, pt.offset_mapping)
                           if h > left and l < left+len(mark)]
                record = dict(id=r['id'], answer=tok.decode(ids[:stop], skip_special_tokens=False),
                              truncated=stop==len(ids), output_ids=ids[:stop],
                              prompt_tokens=int(args.attention_mask[j].sum()),
                              passage_tokens=len(pt.input_ids), standalone_ids=pieces,
                              target_ids=overlap, target_chars=len(mark), output_tokens=stop)
                fp.write(line(record))
            fp.flush()
            print(i+len(batch), '/', len(rows), round(elapsed, 2), 'seconds', flush=True)
    env.update(peak_bytes=torch.cuda.max_memory_allocated(), answers_hash=digest(path/'answers.jsonl'),
               finished_utc=datetime.now(timezone.utc).isoformat())
    dump(path / 'manifest.json', env)


if __name__ == '__main__':
    main()
