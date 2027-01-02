"""Complete all ballots on any disputed case, plus three checks. Blind to correctness."""
import argparse
import itertools
import json
import time
from pathlib import Path

from protocol import OPTIONS, SHA, digest, frame, pool, sha, task, ROLES
from run import SETTINGS, gpu, server
from score import ARMS, check, id_list, vote


def requests(records, cases):
    calls = {r['id']:r for r in records}
    requested = set()
    for key, case in cases.items():
        if int(key[1:]) > 3 and all(len({calls[i]['response'] for i in id_list(key,a)}) == 1
                                   for a in ARMS):
            continue
        for arm in ARMS:
            ids = id_list(key,arm)
            first = [calls[i]['response'] for i in ids]
            for source in ids:
                if source in requested:
                    continue
                requested.add(source)
                r = calls[source]
                top = r['response']
                suffix = ROLES[r['agent']]+'\n'
                if r['stage'] == 'transfer':
                    suffix += 'Apply this method from a teammate:\n'+calls['lesson']['response']+'\n'
                if r['stage'] == 'copy':
                    suffix += 'You were asked to copy the first choice '+first[0]+'.\n'
                suffix += (f'Keep your submitted first choice {top}. Independently rank the other '
                           'three passages by relevance, best to worst. Return only the three '
                           'remaining letters in order, using each once.')
                prompt = frame(task(case)+suffix)
                remaining = OPTIONS.replace(top,'')
                grammar = 'root ::= '+' | '.join('"'+''.join(p)+'"' for p in itertools.permutations(remaining))
                yield r, prompt, grammar


def main():
    p = argparse.ArgumentParser()
    for name in ('data','model','server','run','out'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--cuda-dir',type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    source = a.run/'calls.jsonl'
    records = [json.loads(s) for s in source.read_text('utf8').splitlines()]
    _, cases = pool(a.data)
    jobs = list(requests(records,cases))
    print(len(jobs),'ranking calls', flush=True)
    check(digest(a.model)==SHA, 'model mismatch')
    meta = dict(before=gpu(),script=digest(__file__),source=digest(source))
    with server(a,meta) as call, (a.out/'tails.jsonl').open('x',encoding='utf8') as f:
        start = time.perf_counter()
        for r,prompt,grammar in jobs:
            seed = r['seed']+20000
            ids = call('tokenize',content=prompt,add_special=False,parse_special=True)['tokens']
            check(len(ids)+4<=6144,'context overflow')
            t = time.perf_counter()
            out = call('completion',prompt=ids,grammar=grammar,n_predict=4,seed=seed,**SETTINGS)
            ms = round((time.perf_counter()-t)*1000,3)
            check(not out.get('truncated') and out['tokens_evaluated']==len(ids),'input truncated')
            tail = out['content']
            check(sorted(r['response']+tail)==list(OPTIONS),'invalid ballot')
            row = dict(id=r['id']+'-tail', stage='rank', case=r['case'],agent=r['agent'],
                       seed=seed, parents=[r['id']]+r['parents'], prompt_sha256=sha(prompt),
                       response=tail, input_tokens=len(ids),output_tokens=out['tokens_predicted'],
                       duration_ms=ms)
            f.write(json.dumps(row)+'\n')
            f.flush()
        meta['elapsed_s'] = round(time.perf_counter()-start,3)
    (a.out/'ranking.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf8')


if __name__ == '__main__':
    main()
